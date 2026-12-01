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

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from .attention import configure_cuda_sdpa_for_groot
from .configuration import Gr00tN1d7CoreConfig
from .embodiment_mlp import CategorySpecificMLP, MultiEmbodimentActionEncoder
from .qwen3_backbone import Qwen3Backbone


def _diffusion_modules():
    try:
        from .dit import AlternateVLDiT, DiT, SelfAttentionTransformer
    except ImportError as exc:
        raise ImportError(
            "Install the GR00T requirements, including diffusers>=0.30,<0.36."
        ) from exc
    return AlternateVLDiT, DiT, SelfAttentionTransformer


def _noise(shape, device, dtype, rng):
    return torch.randn(shape, device=rng.device if rng else device, dtype=dtype, generator=rng).to(
        device
    )


def _embodiment(action_input):
    # The codec knows the shared projector index before moving tensors to the device.
    index = action_input.get("embodiment_index")
    return action_input["embodiment_id"] if index is None else index


class Gr00tN1d7ActionHead(nn.Module):
    """Action head component for flow matching diffusion policy."""

    supports_gradient_checkpointing = True

    def __init__(self, config: Gr00tN1d7CoreConfig, *, denoiser=None, attention_backend="sdpa"):
        super().__init__()
        configure_cuda_sdpa_for_groot()
        self.config = config
        self.hidden_size = config.hidden_size
        self.input_embedding_dim = config.input_embedding_dim

        if denoiser is None:
            alternate, standard, _ = _diffusion_modules()
            kwargs = dict(
                config.diffusion_model_cfg, cross_attention_dim=config.backbone_embedding_dim
            )
            if config.use_alternate_vl_dit:
                denoiser = alternate(
                    **kwargs, attend_text_every_n_blocks=config.attend_text_every_n_blocks
                )
            else:
                denoiser = standard(**kwargs)
        self.model = denoiser
        self.action_dim = config.max_action_dim
        self.action_horizon = config.action_horizon
        self.num_inference_timesteps = config.num_inference_timesteps

        self.state_encoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=config.max_state_dim * config.state_history_length,
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        )
        self.action_encoder = MultiEmbodimentActionEncoder(
            action_dim=self.action_dim,
            hidden_size=self.input_embedding_dim,
            num_embodiments=config.max_num_embodiments,
        )
        self.action_decoder = CategorySpecificMLP(
            num_categories=config.max_num_embodiments,
            input_dim=self.hidden_size,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )

        self.vlln = (
            nn.LayerNorm(config.backbone_embedding_dim) if config.use_vlln else nn.Identity()
        )

        vl_self_attention_cfg = getattr(config, "vl_self_attention_cfg", None)
        if vl_self_attention_cfg and vl_self_attention_cfg.get("num_layers", 0) > 0:
            _, _, attention_cls = _diffusion_modules()
            self.vl_self_attention = attention_cls(**vl_self_attention_cfg)
        else:
            self.vl_self_attention = nn.Identity()

        if config.add_pos_embed:
            self.position_embedding = nn.Embedding(config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        # State dropout parameters
        self.state_dropout_prob = config.state_dropout_prob
        self.memory_encoder = None
        self.tune_memory = True

        for block in self.modules():
            if hasattr(block, "force_math_sdpa"):
                block.force_math_sdpa = attention_backend == "eager"
        self.num_timestep_buckets = config.num_timestep_buckets
        self.set_trainable_parameters(
            config.tune_projector, config.tune_diffusion_model, config.tune_vlln
        )

    def _memory_blocks(self):
        return [
            block
            for block in getattr(self.model, "transformer_blocks", ())
            if getattr(block, "memory_modulation", None) is not None
        ]

    def set_trainable_parameters(
        self,
        tune_projector: bool,
        tune_diffusion_model: bool,
        tune_vlln: bool,
        tune_memory: bool = True,
    ):
        self.tune_projector = tune_projector
        self.tune_diffusion_model = tune_diffusion_model
        self.tune_vlln = tune_vlln
        self.tune_memory = tune_memory
        for p in self.parameters():
            p.requires_grad = True
        if not tune_projector:
            self.state_encoder.requires_grad_(False)
            self.action_encoder.requires_grad_(False)
            self.action_decoder.requires_grad_(False)
            if self.config.add_pos_embed:
                self.position_embedding.requires_grad_(False)
        if not tune_diffusion_model:
            self.model.requires_grad_(False)
        if not tune_vlln:
            self.vlln.requires_grad_(False)
            self.vl_self_attention.requires_grad_(False)
        if self.memory_encoder is not None:
            self.memory_encoder.requires_grad_(tune_memory)
        for block in self._memory_blocks():
            block.memory_modulation.requires_grad_(tune_memory)

    def set_frozen_modules_to_eval_mode(self):
        """
        Huggingface will call model.train() at each training_step. To ensure
        the expected behaviors for modules like dropout, batchnorm, etc., we
        need to call model.eval() for the frozen modules.
        """
        if self.training:
            if not self.tune_projector:
                self.state_encoder.eval()
                self.action_encoder.eval()
                self.action_decoder.eval()
                if self.config.add_pos_embed:
                    self.position_embedding.eval()
            if not self.tune_diffusion_model:
                self.model.eval()
                if self.tune_memory:
                    for block in self._memory_blocks():
                        block.memory_modulation.train()
            if not self.tune_vlln:
                self.vlln.eval()
                self.vl_self_attention.eval()
            if self.memory_encoder is not None and not self.tune_memory:
                self.memory_encoder.eval()

    def _encode_memory(self, memory_inputs, *, batch_size: int, device, dtype):
        if self.memory_encoder is None:
            if memory_inputs is not None:
                raise ValueError("Memory inputs require an installed GR00T memory encoder.")
            return {}
        if not isinstance(memory_inputs, (tuple, list)) or len(memory_inputs) != 3:
            raise ValueError("GR00T Memory requires memory_inputs=(features, positions, mask).")
        features, positions, mask = memory_inputs
        if (
            not isinstance(features, torch.Tensor)
            or not isinstance(positions, torch.Tensor)
            or not isinstance(mask, torch.Tensor)
            or features.ndim != 3
            or positions.ndim != 3
            or mask.ndim != 2
            or features.shape[0] != batch_size
            or features.shape[2] != 2048
            or positions.shape != (batch_size, features.shape[1], 768)
            or mask.shape != (batch_size, features.shape[1])
            or features.shape[1] < 1
            or mask.dtype != torch.bool
        ):
            raise ValueError("Invalid GR00T memory_inputs shapes or mask dtype.")
        if not mask.any(dim=-1).all():
            raise ValueError("GR00T Memory requires at least one valid frame per sample.")
        tokens = self.memory_encoder(
            features.to(device=device, dtype=dtype),
            positions.to(device=device, dtype=dtype),
        )
        return {"memory_tokens": tokens, "memory_mask": mask.to(device=device)}

    def sample_time(self, batch_size, *, device, dtype, rng=None):
        sample_device = rng.device if rng else device

        def gamma(concentration):
            shape = torch.full(
                (batch_size,), concentration, device=sample_device, dtype=torch.float32
            )
            return torch._standard_gamma(shape, generator=rng)

        x, y = gamma(self.config.noise_beta_alpha), gamma(self.config.noise_beta_beta)
        return ((1 - x / (x + y)) * self.config.noise_s).to(device=device, dtype=dtype)

    def process_backbone_output(self, backbone_output):
        features = self.vlln(backbone_output["backbone_features"])
        if not isinstance(self.vl_self_attention, nn.Identity):
            features = self.vl_self_attention(
                features, attention_mask=backbone_output["backbone_attention_mask"]
            )
        return {**backbone_output, "backbone_features": features}

    def encode_features(self, backbone_output, action_input, *, memory_inputs=None):
        self.set_frozen_modules_to_eval_mode()
        processed = self.process_backbone_output(backbone_output)
        state = action_input["state"]
        if state.shape[1:] != (self.config.state_history_length, self.config.max_state_dim):
            raise ValueError(f"Unexpected GR00T state history shape {tuple(state.shape)}")
        features = self.state_encoder(state.flatten(1).unsqueeze(1), _embodiment(action_input))
        result = dict(
            backbone_output=backbone_output,
            backbone_features=processed["backbone_features"],
            state_features=features,
        )
        result.update(
            self._encode_memory(
                memory_inputs,
                batch_size=len(state),
                device=features.device,
                dtype=features.dtype,
            )
        )
        return result

    def _velocity(
        self,
        actions,
        timesteps,
        embodiment_id,
        backbone_features,
        state_features,
        backbone_output,
        *,
        sa_attention_mask=None,
        memory_tokens=None,
        memory_mask=None,
        memory_kv=None,
    ):
        features = self.action_encoder(actions, timesteps, embodiment_id)
        if self.config.add_pos_embed:
            positions = torch.arange(features.shape[1], device=features.device)
            features = features + self.position_embedding(positions)
        mask = backbone_output["backbone_attention_mask"]
        kwargs = {}
        if self.config.use_alternate_vl_dit:
            kwargs.update(image_mask=backbone_output["image_mask"], backbone_attention_mask=mask)
        if memory_tokens is not None or self._memory_blocks():
            kwargs.update(
                memory_tokens=memory_tokens,
                memory_mask=memory_mask,
                memory_kv=memory_kv,
            )
        out = self.model(
            hidden_states=torch.cat([state_features, features], dim=1),
            encoder_hidden_states=backbone_features,
            timestep=timesteps,
            encoder_attention_mask=mask,
            attention_mask=sa_attention_mask,
            **kwargs,
        )
        return self.action_decoder(out[:, -actions.shape[1] :], embodiment_id)

    def compute_loss(self, backbone_output, action_input, *, rng=None, memory_inputs=None):
        """Use rng for flow noise, Beta time and state dropout. Module dropout uses global RNG."""
        features = self.encode_features(
            backbone_output, action_input, memory_inputs=memory_inputs
        )
        actions = action_input["action"]
        mask = action_input["action_mask"]
        if mask.shape != actions.shape:
            raise ValueError(
                f"action_mask shape {tuple(mask.shape)} must match actions {tuple(actions.shape)}"
            )
        mask_bool = mask.bool()
        if not torch.isfinite(actions[mask_bool]).all():
            raise ValueError("Unmasked actions must be finite.")
        masked_actions = torch.where(mask_bool, actions, torch.zeros_like(actions))
        sa_mask = torch.cat(
            (
                torch.ones((len(actions), 1), dtype=torch.bool, device=actions.device),
                mask_bool.any(dim=-1),
            ),
            dim=1,
        )
        if self.training and self.state_dropout_prob:
            keep = (
                torch.rand(
                    (len(actions), 1, 1),
                    device=rng.device if rng else actions.device,
                    generator=rng,
                )
                >= self.state_dropout_prob
            )
            features["state_features"] = features["state_features"] * keep.to(actions.device)
        noise = _noise(actions.shape, actions.device, actions.dtype, rng)
        t = self.sample_time(len(actions), device=actions.device, dtype=torch.float32, rng=rng)
        t = t[:, None, None]
        # Compute bucket indices in FP32: BF16 can round noise_s to one.
        noisy_trajectory = ((1 - t) * noise + t * masked_actions).to(actions.dtype)
        velocity = masked_actions - noise
        timesteps = (t[:, 0, 0] * self.num_timestep_buckets).long()
        pred = self._velocity(
            noisy_trajectory,
            timesteps,
            _embodiment(action_input),
            sa_attention_mask=sa_mask,
            **features,
        )
        if mask.shape != pred.shape:
            raise ValueError(
                f"action_mask shape {tuple(mask.shape)} must match prediction {tuple(pred.shape)}"
            )
        action_loss = torch.where(
            mask_bool, F.mse_loss(pred.float(), velocity.float(), reduction="none"), 0.0
        )
        total, count = action_loss.sum(), mask_bool.sum()
        if self.training and dist.is_initialized():
            # DDP and FSDP average gradients across ranks. Weight each valid action element equally.
            totals = torch.stack((total.detach(), count.detach()))
            dist.all_reduce(totals)
            denominator = totals[1] + 1e-6
            local = total * (dist.get_world_size() / denominator)
            loss = totals[0] / denominator + (local - local.detach())
        else:
            loss = total / (count + 1e-6)
        return dict(
            loss=loss,
            action_loss=action_loss,
            action_mask=mask,
            state_features=features["state_features"],
            backbone_features=features["backbone_features"],
        )

    def forward(self, backbone_output, action_input, *, rng=None, memory_inputs=None):
        return self.compute_loss(
            backbone_output, action_input, rng=rng, memory_inputs=memory_inputs
        )

    def sample_actions_with_features(
        self,
        backbone_features,
        state_features,
        embodiment_id,
        backbone_output,
        action_input=None,
        *,
        memory_tokens=None,
        memory_mask=None,
        num_steps=None,
        noise=None,
        rng=None,
        options=None,
        _cache_memory: bool | None = None,
    ):
        steps = self.num_inference_timesteps if num_steps is None else num_steps
        if type(steps) is not int or steps < 1:
            raise ValueError(f"num_steps must be a positive integer, got {steps!r}")
        shape = (len(state_features), self.action_horizon, self.action_dim)
        device, dtype = state_features.device, state_features.dtype
        actions = _noise(shape, device, dtype, rng) if noise is None else noise.to(device, dtype)
        if actions.shape != shape:
            raise ValueError(f"Expected noise shape {shape}, got {tuple(actions.shape)}")
        use_cache = (not self.training) if _cache_memory is None else bool(_cache_memory)
        if use_cache and self.training and memory_tokens is not None:
            raise RuntimeError("History KV caching requires eval mode.")
        memory_kv = None
        if memory_tokens is not None and use_cache and hasattr(self.model, "transformer_blocks"):
            memory_kv = tuple(
                None
                if getattr(block, "memory_modulation", None) is None
                else block.memory_modulation.attention.prepare_memory(memory_tokens)
                for block in self.model.transformer_blocks
            )
        vel_strength = (options or {}).get("vel_strength", 1.0)
        for step in range(steps):
            t = int((step / float(steps)) * self.num_timestep_buckets)
            times = torch.full((shape[0],), t, device=device, dtype=torch.long)
            pred = self._velocity(
                actions,
                times,
                embodiment_id,
                backbone_features,
                state_features,
                backbone_output,
                memory_tokens=memory_tokens,
                memory_mask=memory_mask,
                memory_kv=memory_kv,
            )
            actions = actions + (1.0 / steps) * pred * vel_strength
        return dict(
            action_pred=actions, backbone_features=backbone_features, state_features=state_features
        )

    def sample_actions(self, backbone_output, action_input, *, memory_inputs=None, **kwargs):
        return self.sample_actions_with_features(
            **self.encode_features(backbone_output, action_input, memory_inputs=memory_inputs),
            embodiment_id=_embodiment(action_input),
            action_input=action_input,
            **kwargs,
        )


class Gr00tN1d7Core(nn.Module):
    """Native GR00T backbone and flow-matching action head."""

    def __init__(
        self,
        config: Gr00tN1d7CoreConfig,
        *,
        backbone=None,
        backbone_config=None,
        backbone_path=None,
        local_files_only=True,
        attention_backend="sdpa",
        denoiser=None,
    ):
        super().__init__()
        self.config = config
        self.backbone = (
            backbone
            if backbone is not None
            else Qwen3Backbone(
                backbone_path or config.model_name,
                backbone_config=backbone_config,
                local_files_only=local_files_only,
                select_layer=config.select_layer,
                attention_backend=attention_backend,
                tune_llm=config.tune_llm,
                tune_visual=config.tune_visual,
                tune_top_llm_layers=config.tune_top_llm_layers,
            )
        )
        self.action_head = Gr00tN1d7ActionHead(
            config, denoiser=denoiser, attention_backend=attention_backend
        )

    def encode_features(self, vl_input, action_input, *, memory_inputs=None):
        return self.action_head.encode_features(
            self.backbone(vl_input), action_input, memory_inputs=memory_inputs
        )

    def compute_loss(
        self, vl_input, action_input, *, rng=None, backbone_output=None, memory_inputs=None
    ):
        if backbone_output is None:
            backbone_output = self.backbone(vl_input)
        return self.action_head(
            backbone_output, action_input, rng=rng, memory_inputs=memory_inputs
        )

    def forward(self, vl_input, action_input, *, rng=None, memory_inputs=None):
        return self.compute_loss(
            vl_input, action_input, rng=rng, memory_inputs=memory_inputs
        )

    def sample_actions(self, vl_input, action_input, **kwargs):
        return self.action_head.sample_actions(self.backbone(vl_input), action_input, **kwargs)

    def sample_actions_with_features(self, *args, **kwargs):
        return self.action_head.sample_actions_with_features(*args, **kwargs)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        enable = getattr(self.backbone, "gradient_checkpointing_enable", None)
        if enable:
            enable(gradient_checkpointing_kwargs)
        for module in (self.action_head.model, self.action_head.vl_self_attention):
            if hasattr(module, "gradient_checkpointing"):
                module.gradient_checkpointing = True
                module.gradient_checkpointing_kwargs = {
                    "use_reentrant": False,
                    **(gradient_checkpointing_kwargs or {}),
                }

    def gradient_checkpointing_disable(self):
        disable = getattr(self.backbone, "gradient_checkpointing_disable", None)
        if disable:
            disable()
        for module in (self.action_head.model, self.action_head.vl_self_attention):
            if hasattr(module, "gradient_checkpointing"):
                module.gradient_checkpointing = False
