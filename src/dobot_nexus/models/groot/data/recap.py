"""Adapt RECAP advantage labels and dual-condition VLM inputs to GR00T-N1.7."""

from __future__ import annotations

import re
from collections.abc import Mapping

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
    sequences = (tokens, mask, condition_input_ids, condition_attention_mask)
    tensors = (*sequences, use_condition)
    error = "RECAP condition token/mask batch shapes, dtypes or devices disagree."
    if not all(isinstance(t, torch.Tensor) for t in tensors) or tokens.ndim != 2:
        raise ValueError(error)
    if len({t.device for t in tensors}) != 1 or any(t.shape != tokens.shape for t in sequences):
        raise ValueError(error)
    if tokens.dtype != torch.long or condition_input_ids.dtype != torch.long:
        raise ValueError(error)
    mask_types = (torch.bool, torch.int64, torch.int32)
    if condition_attention_mask.dtype != torch.bool or mask.dtype not in mask_types:
        raise ValueError(error)
    if use_condition.dtype != torch.bool or use_condition.shape != (len(tokens),):
        raise ValueError(error)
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

    def _encode_dual_vision_language(
        self, images, base_prompts: list[str], cond_prompts: list[str]
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        pictures = [[self._image(frame) for frame in frames] for frames in images]
        all_images = [image for row in pictures for image in row]
        base_texts = self._chat_texts(pictures, base_prompts)
        cond_texts = self._chat_texts(pictures, cond_prompts)

        vl_input = self._process_chat(base_texts, all_images)
        image_grid_thw = vl_input["image_grid_thw"]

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
            vl_input["input_ids"].long(), vl_input["attention_mask"], cond_ids.long(), cond_mask
        )
        vl_input.update(input_ids=base_ids, attention_mask=base_mask)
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
        encoded = self._encode_items(items)
        vl_input, cond_ids, cond_mask = self._encode_dual_vision_language(
            images, base_prompts, cond_prompts
        )
        return dict(
            vl_input=vl_input,
            **encoded,
            positive=torch.tensor(positives, dtype=torch.bool),
            condition_input_ids=cond_ids,
            condition_attention_mask=cond_mask,
        )

    def encode_conditioned_observation(self, observation, condition: str):
        prompts = [
            format_recap_prompt(task, condition, formalize=self.model_config.formalize_language)
            for task in observation.prompt
        ]
        vl_input = self._vision_language(self._observation_frames(observation), prompts)
        vl_input["input_ids"] = vl_input["input_ids"].long()
        return dict(vl_input=vl_input, **self._encode_states_and_actions(observation.state))
