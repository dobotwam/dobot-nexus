"""Adapt RECAP advantage labels and dual-condition VLM inputs to GR00T-N1.7."""

from __future__ import annotations

import re
from collections.abc import Mapping

import numpy as np
import torch
from torch.nn import functional as F

from dobot_nexus.algorithms.recap.annotations import load_annotation_manifest, read_policy_labels
from dobot_nexus.algorithms.recap.conditioning import condition_prompt
from dobot_nexus.algorithms.recap.data import (
    _index_integer,
    build_frame_index,
    resolve_policy_dataset_spec,
)
from dobot_nexus.algorithms.recap.types import FrameKey

from .pipeline import GrootPipeline


def format_recap_prompt(raw_task: str, condition: str, *, formalize: bool = False) -> str:
    """Validate reserved tags on the raw task, optionally formalize task text, then tag."""
    condition_prompt(raw_task, "base")
    if formalize:
        task = re.sub(r"[^\w\s]", "", raw_task.lower()).strip()
        if not task:
            raise ValueError("Task prompt is empty after formalize_language normalization.")
    else:
        task = raw_task
    return condition_prompt(task, condition)


def route_vl_input(
    vl_input: Mapping[str, torch.Tensor],
    condition_input_ids: torch.Tensor,
    condition_attention_mask: torch.Tensor,
    use_condition: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Select per-sample base or conditioned VLM token sequences without copying pixels."""
    tokens = vl_input.get("input_ids")
    mask = vl_input.get("attention_mask")
    if (
        not isinstance(tokens, torch.Tensor)
        or not isinstance(mask, torch.Tensor)
        or not isinstance(condition_input_ids, torch.Tensor)
        or not isinstance(condition_attention_mask, torch.Tensor)
        or not isinstance(use_condition, torch.Tensor)
        or tokens.ndim != 2
        or tokens.dtype != torch.int64
        or condition_input_ids.shape != tokens.shape
        or condition_input_ids.dtype != tokens.dtype
        or mask.shape != tokens.shape
        or mask.dtype not in {torch.bool, torch.int64, torch.int32}
        or condition_attention_mask.shape != tokens.shape
        or condition_attention_mask.dtype != torch.bool
        or use_condition.dtype != torch.bool
        or use_condition.shape != (tokens.shape[0],)
        or len(
            {
                v.device
                for v in (
                    tokens,
                    mask,
                    condition_input_ids,
                    condition_attention_mask,
                    use_condition,
                )
            }
        )
        != 1
    ):
        raise ValueError("RECAP condition token/mask batch shapes, dtypes or devices disagree.")
    routed_mask = torch.where(
        use_condition[:, None], condition_attention_mask, mask.bool()
    ).to(dtype=mask.dtype)
    return {
        **vl_input,
        "input_ids": torch.where(use_condition[:, None], condition_input_ids, tokens),
        "attention_mask": routed_mask,
    }


class ReCapPipeline(GrootPipeline):
    def __init__(self, root_config, model_config, *, processor=None, mode=None):
        super().__init__(root_config, model_config, processor=processor, mode=mode)
        resolved_mode = mode or root_config.get("task")
        self.labels = None
        self.label_rows = {}
        if resolved_mode == "train":
            directory = root_config.data.recap.annotations
            manifest = load_annotation_manifest(directory, stage="labels")
            if manifest["advantage_config"]["n_step"] != model_config.action_horizon:
                raise ValueError("RECAP advantage.n_step must match model.action_horizon.")
            spec = resolve_policy_dataset_spec(root_config, manifest)
            recorded_images = manifest.get("dataset_config", {}).get("image_fields", {})
            if list(recorded_images.items()) != list(model_config.camera_mapping.items()):
                raise ValueError(
                    "RECAP camera mapping and order must match the annotation manifest."
                )
            index = build_frame_index(spec)
            self.labels = read_policy_labels(directory, expected_index=index)
            self.label_rows = self.labels.row_lookup()

    def _fit_vl_capacity(
        self, ids: torch.Tensor, mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        resolved_mask = torch.ones_like(ids) if mask is None else mask
        vl_attention = self.model_config.vl_self_attention_cfg or {}
        if vl_attention.get("num_layers", 0) > 0 and (
            vl_attention.get("positional_embeddings", "sinusoidal") == "sinusoidal"
        ):
            capacity = vl_attention.get("max_num_positional_embeddings", 512)
            if ids.shape[1] > capacity:
                length = int(resolved_mask.bool().sum(1).max().item())
                if length > capacity:
                    raise ValueError(
                        f"GR00T observation has {length} valid tokens, exceeding the "
                        f"VL self-attention positional embedding capacity of {capacity}"
                    )
                start = ids.shape[1] - capacity
                if resolved_mask[:, :start].any():
                    raise ValueError("Expected left-padded VL tokens within positional capacity")
                ids, resolved_mask = ids[:, start:], resolved_mask[:, start:]
        return ids.to(dtype=torch.long), resolved_mask

    def _left_pad_pair(
        self,
        base_ids: torch.Tensor,
        base_mask: torch.Tensor,
        cond_ids: torch.Tensor,
        cond_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pad_token_id = getattr(self.processor.tokenizer, "pad_token_id", None)
        pad_id = 0 if pad_token_id is None else int(pad_token_id)
        width = max(base_ids.shape[1], cond_ids.shape[1])
        if base_ids.shape[1] < width:
            pad = width - base_ids.shape[1]
            base_ids = F.pad(base_ids, (pad, 0), value=pad_id)
            base_mask = F.pad(base_mask, (pad, 0), value=0)
        if cond_ids.shape[1] < width:
            pad = width - cond_ids.shape[1]
            cond_ids = F.pad(cond_ids, (pad, 0), value=pad_id)
            cond_mask = F.pad(cond_mask, (pad, 0), value=0)
        return base_ids, base_mask, cond_ids, cond_mask.bool()

    def _chat_texts(self, pictures, prompts: list[str]) -> list[str]:
        texts = []
        for row, prompt in zip(pictures, prompts, strict=True):
            content = [{"type": "image", "image": image} for image in row]
            content.append({"type": "text", "text": prompt})
            texts.append(
                self.processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
        return texts

    def _encode_dual_vision_language(
        self, images, base_prompts: list[str], cond_prompts: list[str]
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        pictures = [[self._image(frame) for frame in frames] for frames in images]
        all_images = [image for row in pictures for image in row]
        base_texts = self._chat_texts(pictures, base_prompts)
        cond_texts = self._chat_texts(pictures, cond_prompts)

        base_processed = self.processor(
            text=base_texts, images=all_images, return_tensors="pt", padding=True
        )
        base_ids, base_mask = self._fit_vl_capacity(
            base_processed["input_ids"], base_processed.get("attention_mask")
        )
        pixel_values = base_processed["pixel_values"]
        image_grid_thw = base_processed["image_grid_thw"]

        image_token = getattr(self.processor, "image_token", None)
        image_proc = getattr(self.processor, "image_processor", None)
        merge_size = getattr(image_proc, "merge_size", None)
        if (
            isinstance(image_token, str)
            and image_token
            and isinstance(merge_size, int)
            and callable(self.processor.tokenizer)
        ):
            merge_length = merge_size**2
            grid_cpu = image_grid_thw.detach().cpu()
            expanded = []
            img_idx = 0
            for item in cond_texts:
                rendered = item
                while image_token in rendered:
                    count = int(grid_cpu[img_idx].prod().item()) // merge_length
                    rendered = rendered.replace(image_token, "<|placeholder|>" * count, 1)
                    img_idx += 1
                expanded.append(rendered.replace("<|placeholder|>", image_token))
            if img_idx != len(grid_cpu):
                raise RuntimeError(
                    "Conditioned chat template image token count disagrees with image_grid_thw."
                )
            cond_processed = self.processor.tokenizer(expanded, return_tensors="pt", padding=True)
        else:
            cond_processed = self.processor(
                text=cond_texts, images=all_images, return_tensors="pt", padding=True
            )
        cond_ids, cond_mask = self._fit_vl_capacity(
            cond_processed["input_ids"], cond_processed.get("attention_mask")
        )
        base_ids, base_mask, cond_ids, cond_mask = self._left_pad_pair(
            base_ids, base_mask, cond_ids, cond_mask
        )
        vl_input = {
            "input_ids": base_ids,
            "attention_mask": base_mask,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }
        return vl_input, cond_ids, cond_mask

    def collate_items(self, items):
        if self.labels is None:
            raise RuntimeError("RECAP training labels have not been loaded.")
        cfg = self.model_config
        if not items:
            raise ValueError("Cannot collate an empty GR00T RECAP batch")
        images = [[frame[key] for key in cfg.camera_mapping.values()] for frame in items]
        positives = []
        base_prompts = []
        cond_prompts = []
        for frame in items:
            key = FrameKey(
                self.labels.index.dataset_id,
                _index_integer(frame["episode_index"], "episode_index"),
                _index_integer(frame["frame_index"], "frame_index"),
            )
            if key not in self.label_rows:
                raise ValueError(f"No RECAP label for {key}.")
            pos = bool(self.labels.positive[self.label_rows[key]])
            positives.append(pos)
            raw_task = self._prompt(frame)
            base_prompts.append(
                format_recap_prompt(raw_task, "base", formalize=cfg.formalize_language)
            )
            cond_prompts.append(
                format_recap_prompt(
                    raw_task,
                    "positive" if pos else "negative",
                    formalize=cfg.formalize_language,
                )
            )
        pad_key = self.action_key + "_is_pad"
        padding = None
        if self.mask_episode_padding and any(pad_key in frame for frame in items):
            valid = np.zeros(cfg.action_horizon, dtype=bool)
            padding = [frame.get(pad_key, valid) for frame in items]
        encoded = self._encode_states_and_actions(
            [frame[self.state_key] for frame in items],
            [frame[self.action_key] for frame in items],
            padding,
        )
        vl_input, cond_ids, cond_mask = self._encode_dual_vision_language(
            images, base_prompts, cond_prompts
        )
        return dict(
            vl_input=vl_input,
            action_input=encoded["action_input"],
            raw_state=encoded["raw_state"],
            positive=torch.tensor(positives, dtype=torch.bool),
            condition_input_ids=cond_ids,
            condition_attention_mask=cond_mask,
        )

    def _encode_states_and_actions(self, states, actions=None, pad_mask=None):
        cfg = self.model_config
        if self.stats is None:
            raise RuntimeError("Build the training dataloader or set data.norm_stats_path first")
        from dobot_nexus.data import apply_action_transform, normalize

        states = np.asarray(states)
        if states.ndim == 2:
            states = states[:, None, :]
        if states.ndim != 3 or states.shape[-1] != cfg.state_dim:
            raise ValueError(f"Expected state_dim={cfg.state_dim}, got shape {states.shape}")
        if states.shape[1] != cfg.state_history_length:
            raise ValueError(f"Expected state_history_length={cfg.state_history_length}")
        raw_state = states[:, -1]
        batch = len(states)
        state = torch.zeros(batch, cfg.state_history_length, cfg.max_state_dim, dtype=torch.float32)
        state[..., : cfg.state_dim] = torch.as_tensor(
            normalize(states, self.stats["state"], mode=self.normalization)
        )
        shape = (batch, cfg.action_horizon, cfg.max_action_dim)
        mask = torch.zeros(shape, dtype=torch.float32)
        mask[..., : cfg.action_dim] = 1
        if pad_mask is not None:
            padded = torch.as_tensor(np.asarray(pad_mask), dtype=torch.bool)
            if padded.shape != shape[:2]:
                raise ValueError(f"Expected action padding mask shape {shape[:2]}")
            mask[padded] = 0
        inputs = dict(
            state=state,
            embodiment_id=torch.full((batch,), cfg.embodiment_id, dtype=torch.long),
            embodiment_index=cfg.embodiment_id,
            action_mask=mask,
        )
        if actions is not None:
            actions = np.asarray(actions)
            if actions.shape != (batch, cfg.action_horizon, cfg.action_dim):
                raise ValueError(
                    f"Expected actions [B,{cfg.action_horizon},{cfg.action_dim}], "
                    f"got {actions.shape}"
                )
            transformed = apply_action_transform(actions, raw_state, self.action_transform)
            scaled = normalize(transformed, self.stats["actions"], mode=self.normalization)
            inputs["action"] = torch.zeros(shape, dtype=torch.float32)
            inputs["action"][..., : cfg.action_dim] = torch.as_tensor(scaled)
        return dict(
            action_input=inputs,
            raw_state=torch.tensor(raw_state, dtype=torch.float32),
        )

    def encode_conditioned_observation(self, observation, condition: str):
        frames = [
            [observation.images[k][i] for k in self.model_config.camera_names]
            for i in range(observation.batch_size)
        ]
        prompts = [
            format_recap_prompt(task, condition, formalize=self.model_config.formalize_language)
            for task in observation.prompt
        ]
        pictures = [[self._image(frame) for frame in row] for row in frames]
        all_images = [image for row in pictures for image in row]
        texts = self._chat_texts(pictures, prompts)
        processed = self.processor(
            text=texts, images=all_images, return_tensors="pt", padding=True
        )
        ids, mask = self._fit_vl_capacity(
            processed["input_ids"], processed.get("attention_mask")
        )
        encoded = self._encode_states_and_actions(observation.state)
        return dict(
            vl_input={
                "input_ids": ids,
                "attention_mask": mask,
                "pixel_values": processed["pixel_values"],
                "image_grid_thw": processed["image_grid_thw"],
            },
            action_input=encoded["action_input"],
            raw_state=encoded["raw_state"],
        )
