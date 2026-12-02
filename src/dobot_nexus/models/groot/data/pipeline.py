"""GR00T's shared training and inference image, language, state and action codec."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dobot_nexus.data import (
    ActionTransform,
    apply_action_transform,
    invert_action_transform,
    load_norm_stats,
    normalize,
    unnormalize,
    validate_norm_stats,
)
from dobot_nexus.data.images import convert_image, resize_with_pad
from dobot_nexus.data.lerobot import (
    LeRobotNormStatsSpec,
    load_info,
    resolve_or_compute_lerobot_norm_stats,
)

from ..configuration_groot import _bool
from .source import build_source


@dataclass
class EncodedObservation:
    vl_input: dict[str, torch.Tensor]
    action_input: dict[str, torch.Tensor | int]
    raw_state: torch.Tensor
    model_kwargs: dict[str, Any] = field(default_factory=dict)


def _load_processor(path, local_files_only):
    try:
        from transformers import AutoProcessor
    except ImportError as exc:
        raise ImportError("GR00T image processing requires dobot-nexus[groot].") from exc
    try:
        from transformers import Qwen3VLProcessor

        return Qwen3VLProcessor.from_pretrained(path, local_files_only=local_files_only)
    except (ImportError, ValueError, OSError):
        return AutoProcessor.from_pretrained(path, local_files_only=local_files_only)


def _integer_fps(value, field):
    if value is None:
        return None
    message = f"{field} must be a positive integer frame rate, got {value!r}"
    try:
        fps = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if isinstance(value, bool) or not fps.is_integer() or fps <= 0:
        raise ValueError(message)
    return int(fps)


def _dataset_fps(data):
    fps = _integer_fps(data.get("fps"), "data.fps")
    native_fps = _integer_fps(load_info(data["path"]).get("fps"), "dataset native fps")
    if fps is not None and native_fps is not None and fps != native_fps:
        raise ValueError(
            f"data.fps={fps} must match the dataset's native fps={native_fps} "
            "so action windows and normalization statistics use the same stride"
        )
    return fps


class GrootPipeline:
    def __init__(self, root_config, model_config, *, processor=None, mode=None):
        self.root_config = root_config
        self.model_config = model_config
        mode = mode or root_config["task"]
        data = root_config.get("data", {})
        self.mask_episode_padding = _bool(
            data.get("mask_episode_padding", True), "data.mask_episode_padding"
        )
        normalization = data.get("normalization")
        self.normalization = "quantile" if normalization is None else normalization
        if self.normalization not in {"quantile", "zscore"}:
            raise ValueError(f"Invalid data.normalization {self.normalization!r}")
        mapping = data.get("field_mapping", {})
        self.state_key = mapping.get("state", "observation.state")
        self.action_key = mapping.get("action", "action")
        self.language_key = mapping.get("language", "task")
        self.default_prompt = data.get("default_prompt", "")
        action = data.get("transforms", {}).get("action", {})
        self.action_transform = ActionTransform.create(
            action.get("type", "absolute"),
            action.get("delta_mask"),
            action_dim=model_config.action_dim,
        )
        if (
            self.action_transform.kind == "delta"
            and model_config.state_dim != model_config.action_dim
        ):
            raise ValueError("Delta actions require matching state_dim and action_dim")
        self.stats = None
        self.norm_stats_path = None
        if data.get("norm_stats_path"):
            self._set_stats(Path(data["norm_stats_path"]).expanduser())
        elif mode != "train":
            raise ValueError("GR00T inference requires data.norm_stats_path")
        if processor is None:
            path = (
                model_config.processor_path or model_config.backbone_path or model_config.checkpoint
            )
            if model_config.artifact and mode == "infer":
                path = Path(model_config.artifact) / "deployment/processor"
                if not path.is_dir():
                    raise FileNotFoundError(f"GR00T Artifact processor is missing: {path}")
            if not path:
                raise ValueError("Set model.processor_path to the Qwen3-VL processor directory")
            if not model_config.processor_path and Path(path).expanduser().is_file():
                path = Path(path).expanduser().parent
            processor = _load_processor(path, model_config.local_files_only)
        self.processor = processor
        self.processor.tokenizer.padding_side = "left"

    def save_processor(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        self.processor.save_pretrained(path)
        files = sorted(file for file in path.rglob("*") if file.is_file())
        if not files:
            raise RuntimeError("GR00T processor.save_pretrained produced no files")
        return files

    def _set_stats(self, path):
        path = Path(path)
        if path.is_dir():
            path = path / "norm_stats.json"
        raw = load_norm_stats(path)
        stats = {}
        for name, key, width in (
            ("state", self.state_key, self.model_config.state_dim),
            ("actions", self.action_key, self.model_config.action_dim),
        ):
            item = raw.get(name, raw.get(key))
            if item is None:
                raise ValueError(f"Missing {name} normalization statistics in {path}")
            validate_norm_stats(item, width, mode=self.normalization, name=name)
            stats[name] = item
        self.stats = stats
        self.norm_stats_path = path.resolve()

    def _image(self, value):
        try:
            from PIL import Image, ImageOps
        except ImportError as exc:
            raise ImportError("Install Pillow for GR00T camera preprocessing.") from exc
        array = convert_image(value)
        h, w = self.model_config.image_size
        if h == w:
            return Image.fromarray(resize_with_pad(array, h))
        return ImageOps.pad(Image.fromarray(array), (w, h), method=Image.Resampling.BILINEAR)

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
        return ids, resolved_mask

    def _process_chat(self, texts, images):
        processed = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        ids, mask = self._fit_vl_capacity(processed["input_ids"], processed.get("attention_mask"))
        return {
            "input_ids": ids,
            "attention_mask": mask,
            "pixel_values": processed["pixel_values"],
            "image_grid_thw": processed["image_grid_thw"],
        }

    def _vision_language(self, images, prompts):
        pictures = [[self._image(frame) for frame in row] for row in images]
        texts = self._chat_texts(pictures, prompts)
        return self._process_chat(texts, [image for row in pictures for image in row])

    def _encode_states_and_actions(self, states, actions=None, pad_mask=None):
        cfg = self.model_config
        if self.stats is None:
            raise RuntimeError("Build the training dataloader or set data.norm_stats_path first")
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

    def _prompt(self, frame) -> str:
        return frame.get("prompt") or frame.get(self.language_key) or self.default_prompt

    def collate_items(self, items):
        cfg = self.model_config
        if not items:
            raise ValueError("Cannot collate an empty GR00T batch")
        images = [[frame[key] for key in cfg.camera_mapping.values()] for frame in items]
        prompts = [self._bc_prompt(self._prompt(frame)) for frame in items]
        return dict(**self._encode_items(items), vl_input=self._vision_language(images, prompts))

    def _encode_items(self, items):
        pad_key = self.action_key + "_is_pad"
        padding = None
        if self.mask_episode_padding and any(pad_key in frame for frame in items):
            valid = np.zeros(self.model_config.action_horizon, dtype=bool)
            padding = [frame.get(pad_key, valid) for frame in items]
        return self._encode_states_and_actions(
            [frame[self.state_key] for frame in items],
            [frame[self.action_key] for frame in items],
            padding,
        )

    def _bc_prompt(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Every GR00T sample requires a non-empty task prompt")
        if self.model_config.formalize_language:
            return re.sub(r"[^\w\s]", "", prompt.lower())
        return prompt

    def _observation_frames(self, observation):
        return [
            [observation.images[k][i] for k in self.model_config.camera_names]
            for i in range(observation.batch_size)
        ]

    def encode_observation(self, observation):
        prompts = [self._bc_prompt(task) for task in observation.prompt]
        return dict(
            **self._encode_states_and_actions(observation.state),
            vl_input=self._vision_language(self._observation_frames(observation), prompts),
        )

    def decode_actions(self, actions, raw_state):
        cfg = self.model_config
        if torch.is_tensor(actions):
            actions = actions.detach().cpu().float().numpy()
        if torch.is_tensor(raw_state):
            raw_state = raw_state.detach().cpu().float().numpy()
        value = np.asarray(actions)
        if (
            value.ndim != 3
            or value.shape[0] != len(raw_state)
            or value.shape[1] < cfg.action_horizon
            or value.shape[2] < cfg.action_dim
        ):
            raise ValueError(f"GR00T action output does not cover [B,H,A]: {value.shape}")
        value = unnormalize(
            value[:, : cfg.action_horizon, : cfg.action_dim],
            self.stats["actions"],
            mode=self.normalization,
        )
        return np.ascontiguousarray(
            invert_action_transform(value, raw_state, self.action_transform), dtype=np.float32
        )

    def build_source(self):
        data = self.root_config["data"]
        return build_source(
            data_path=data["path"],
            action_key=self.action_key,
            language_key=self.language_key,
            action_horizon=self.model_config.action_horizon,
            mask_episode_padding=self.mask_episode_padding,
            format_version_name=data.get("format_version", "auto"),
            fps=_dataset_fps(data),
            tolerance_s=data.get("tolerance_s", 1e-4),
        )

    def build_dataloader(self):
        data = self.root_config["data"]
        exp = self.root_config.get("exp", {})
        source = self.build_source()
        if self.stats is None:
            spec = LeRobotNormStatsSpec(
                state_key=self.state_key,
                action_key=self.action_key,
                state_dim=self.model_config.state_dim,
                action_dim=self.model_config.action_dim,
                action_horizon=self.model_config.action_horizon,
                action_transform=self.action_transform,
                mask_episode_padding=self.mask_episode_padding,
            )
            run = exp.get("run_dir") or Path(exp.get("output_dir", "runs")) / exp.get(
                "name", "groot_bc"
            )
            cache = data.get("norm_stats_cache_dir") or Path(run) / "data"
            self._set_stats(
                resolve_or_compute_lerobot_norm_stats(source.dataset_root, spec, cache_root=cache)
            )
        workers = int(data.get("num_workers", 0))
        return torch.utils.data.DataLoader(
            source,
            batch_size=data.get("batch_size", 1),
            shuffle=True,
            num_workers=workers,
            collate_fn=self.collate_items,
            drop_last=_bool(data.get("drop_last", True), "data.drop_last"),
            pin_memory=True,
            persistent_workers=workers > 0,
            prefetch_factor=data.get("prefetch_factor", 2) if workers else None,
            generator=torch.Generator().manual_seed(exp.get("seed", 0)),
        )
