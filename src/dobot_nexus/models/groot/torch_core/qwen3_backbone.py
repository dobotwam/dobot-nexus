# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from collections.abc import Mapping
from types import MethodType

import torch
from torch import nn

from .attention import configure_cuda_sdpa_for_groot


def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
    merge_size = self.spatial_merge_size
    grid_cpu = grid_thw.detach().cpu()
    max_hw = int(grid_cpu[:, 1:].max().item())
    freq_table = self.rotary_pos_emb(max_hw)
    device = freq_table.device
    total_tokens = int((grid_cpu[:, 0] * grid_cpu[:, 1] * grid_cpu[:, 2]).sum().item())
    pos_ids = torch.empty((total_tokens, 2), dtype=torch.long, device=device)
    offset = 0
    for num_frames, height, width in grid_cpu.tolist():
        num_frames = int(num_frames)
        height = int(height)
        width = int(width)
        merged_h, merged_w = height // merge_size, width // merge_size
        block_rows = torch.arange(merged_h, device=device)
        block_cols = torch.arange(merged_w, device=device)
        intra_row = torch.arange(merge_size, device=device)
        intra_col = torch.arange(merge_size, device=device)
        row_idx = (
            block_rows[:, None, None, None] * merge_size + intra_row[None, None, :, None]
        )
        col_idx = (
            block_cols[None, :, None, None] * merge_size + intra_col[None, None, None, :]
        )
        row_idx = row_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)
        col_idx = col_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)
        coords = torch.stack((row_idx, col_idx), dim=-1)
        if num_frames > 1:
            coords = coords.repeat(num_frames, 1)
        num_tokens = coords.shape[0]
        pos_ids[offset : offset + num_tokens] = coords
        offset += num_tokens
    embeddings = freq_table[pos_ids]
    return embeddings.flatten(1)


def get_image_features(
    self, pixel_values: torch.FloatTensor, image_grid_thw: torch.LongTensor | None = None
):
    pixel_values = pixel_values.type(self.visual.dtype)
    image_embeds, deepstack_image_embeds = self.visual(
        pixel_values, grid_thw=image_grid_thw
    )
    grid_cpu = image_grid_thw.detach().cpu()
    split_sizes = (
        (grid_cpu[:, 0] * grid_cpu[:, 1] * grid_cpu[:, 2])
        // (self.visual.spatial_merge_size**2)
    ).tolist()
    image_embeds = torch.split(image_embeds, split_sizes)
    return image_embeds, deepstack_image_embeds


def _patch_qwen3_vl_b300_nvrtc(model) -> None:
    """Bind CPU grid control flow to this GR00T backbone's Qwen3-VL modules."""
    visual = model.visual
    if getattr(visual.rot_pos_emb, "__func__", None) is not rot_pos_emb:
        visual.rot_pos_emb = MethodType(rot_pos_emb, visual)
    if getattr(model.get_image_features, "__func__", None) is not get_image_features:
        model.get_image_features = MethodType(get_image_features, model)


class Qwen3Backbone(nn.Module):
    def __init__(
        self,
        backbone_path=None,
        *,
        backbone_config=None,
        local_files_only=True,
        attention_backend="sdpa",
        select_layer=12,
        tune_llm=False,
        tune_visual=False,
        tune_top_llm_layers=0,
    ):
        super().__init__()
        try:
            from transformers import AutoConfig, Qwen3VLConfig, Qwen3VLForConditionalGeneration
        except ImportError as exc:
            raise ImportError(
                "GR00T requires transformers==4.57.3 in the groot environment."
            ) from exc
        configure_cuda_sdpa_for_groot()
        if isinstance(backbone_config, Mapping):
            cfg = Qwen3VLConfig.from_dict(dict(backbone_config))
        elif backbone_config is not None:
            cfg = backbone_config
        else:
            cfg = AutoConfig.from_pretrained(backbone_path, local_files_only=local_files_only)
        for component in (cfg, cfg.vision_config, cfg.text_config):
            component._attn_implementation = attention_backend
        if cfg.text_config.rope_scaling is None:
            cfg.text_config.rope_scaling = {"rope_type": "default"}
        self.model = Qwen3VLForConditionalGeneration(cfg)
        _patch_qwen3_vl_b300_nvrtc(self.model.model)
        layers = self.model.language_model.layers
        if select_layer > 0:
            while len(layers) > select_layer:
                layers.pop(-1)
            cfg.text_config.num_hidden_layers = len(layers)
        # The LM wrapper records the last decoder output. The bare model's Transformers
        # capture hook replaces that entry with last_hidden_state (after the final norm).
        # Bypass the unused norm while retaining its official weight and checkpoint key.
        language = self.model.language_model
        decoder_output = nn.Identity()
        decoder_output.register_parameter("weight", language.norm.weight)
        language.norm = decoder_output
        # Rotary frequencies are derived non-persistent buffers and have no checkpoint keys.
        # Recreate the two small rotary modules, including the text RoPE's original_inv_freq.
        if self.model.visual.rotary_pos_emb.inv_freq.is_meta:
            with torch.device("cpu"):
                visual = self.model.visual
                rotary = visual.rotary_pos_emb
                visual.rotary_pos_emb = type(rotary)(rotary.inv_freq.numel() * 2)
                language.rotary_emb = type(language.rotary_emb)(config=cfg.text_config)
        self.set_trainable_parameters(tune_llm, tune_visual, tune_top_llm_layers)

    def backbone_config_dict(self):
        return self.model.config.to_dict()

    def _rotary_frequencies(self):
        for rotary in (self.model.visual.rotary_pos_emb, self.model.language_model.rotary_emb):
            for name in ("inv_freq", "original_inv_freq"):
                value = getattr(rotary, name, None)
                if value is not None:
                    yield rotary, name, value

    def restore_fp32_rotary_buffers(self, frequencies=None):
        if frequencies is None:
            frequencies = self._rotary_frequencies()
        for rotary, name, value in frequencies:
            setattr(rotary, name, value.to(device=rotary.inv_freq.device, dtype=torch.float32))

    def _apply(self, fn, recurse=True):
        # Preserve the original values across dtype casts, including unregistered original_inv_freq.
        frequencies = list(self._rotary_frequencies())
        super()._apply(fn, recurse=recurse)
        self.restore_fp32_rotary_buffers(frequencies)
        return self

    def set_trainable_parameters(self, tune_llm, tune_visual, tune_top_llm_layers):
        self.tune_llm = tune_llm
        self.tune_visual = tune_visual
        self.tune_top_llm_layers = tune_top_llm_layers
        self.requires_grad_(False)
        self.model.language_model.requires_grad_(tune_llm)
        self.model.visual.requires_grad_(tune_visual)
        # A truncated text decoder can only consume one DeepStack projection per layer.
        self.model.visual.deepstack_merger_list[
            len(self.model.language_model.layers) :
        ].requires_grad_(False)
        if tune_top_llm_layers:
            self.model.language_model.layers[-tune_top_llm_layers:].requires_grad_(True)
        self.model.language_model.norm.requires_grad_(False)
        if self.model.lm_head.weight is not self.model.language_model.embed_tokens.weight:
            self.model.lm_head.requires_grad_(False)

    def set_frozen_modules_to_eval_mode(self):
        if self.training and not self.tune_visual:
            self.model.visual.eval()
        if self.training and not self.tune_llm:
            self.model.language_model.eval()
            if self.tune_top_llm_layers:
                self.model.language_model.layers[-self.tune_top_llm_layers :].train()

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self):
        self.model.gradient_checkpointing_disable()

    def forward(self, vl_input: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        self.set_frozen_modules_to_eval_mode()
        out = self.model.model(
            **vl_input, output_hidden_states=True, use_cache=False, return_dict=True
        )
        return {
            "backbone_features": out.hidden_states[-1],
            "backbone_attention_mask": vl_input["attention_mask"].bool(),
            "image_mask": vl_input["input_ids"] == self.model.config.image_token_id,
        }
