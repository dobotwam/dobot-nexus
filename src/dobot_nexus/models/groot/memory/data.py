"""Extend GR00T codecs to carry FrameSample history snapshots into DiT blocks."""

from __future__ import annotations

import numpy as np
import torch

from ..data.pipeline import EncodedObservation, GrootPipeline
from ..data_adapter_groot import GrootDataAdapter
from .feature_store import FrameFeatureStore, configured_cache_bytes, history_image_field
from .prepare import _strict_int
from .types import MemoryObservationBatch, MemorySnapshot


def _snapshot_to_tensors(
    history: MemorySnapshot, memory_config, batch_size: int, device=None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    history.validate(memory_config, batch_size)
    tensors = tuple(
        torch.from_numpy(np.array(value, copy=True))
        for value in (history.features, history.positions, history.mask)
    )
    if device is None:
        return tensors
    return tuple(tensor.to(device=device, non_blocking=True) for tensor in tensors)


def _validate_tensor_memory_inputs(
    memory_inputs, memory_config, batch_size: int, device=None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if isinstance(memory_inputs, MemorySnapshot):
        return _snapshot_to_tensors(memory_inputs, memory_config, batch_size, device=device)
    if not isinstance(memory_inputs, (tuple, list)) or len(memory_inputs) != 3:
        raise ValueError("GR00T Memory batch requires memory_inputs=(features, positions, mask).")
    features, positions, mask = memory_inputs
    expected = (
        ("features", features, (batch_size, memory_config.budget, memory_config.image_dim)),
        ("positions", positions, (batch_size, memory_config.budget, memory_config.position_dim)),
        ("mask", mask, (batch_size, memory_config.budget)),
    )
    for name, tensor, shape in expected:
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
            raise ValueError(f"Memory {name} must be a Tensor with shape {shape}.")
        if name == "mask":
            if tensor.dtype != torch.bool:
                raise ValueError("Memory mask must have dtype torch.bool.")
        else:
            if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
                raise ValueError(f"Memory {name} must contain finite floating-point values.")
    if not mask.any(dim=-1).all():
        raise ValueError(
            "Memory requires at least the current frame; empty history is unsupported."
        )
    if device is None:
        return (features, positions, mask)
    return tuple(t.to(device=device, non_blocking=True) for t in (features, positions, mask))


class MemoryPipeline(GrootPipeline):
    def __init__(self, root_config, model_config, memory_config, *, processor=None, mode=None):
        super().__init__(root_config, model_config, processor=processor, mode=mode)
        self.memory_config = memory_config
        resolved_mode = mode or root_config["task"]
        self.store = None
        if resolved_mode == "train":
            data = root_config.get("data", {})
            path = data.get("memory_features")
            identity = data.get("memory_dataset_id")
            if not path or not identity:
                raise ValueError(
                    "Memory training requires data.memory_features and data.memory_dataset_id."
                )
            self.store = FrameFeatureStore(
                path,
                memory_config,
                dataset_id=identity,
                image_field=history_image_field(self, memory_config.camera),
                language_field=self.language_key,
                confirmed_legacy_columns=data.get("memory_legacy_columns"),
                max_cached_episodes=data.get("memory_cache_episodes", 8),
                max_cached_bytes=configured_cache_bytes(data),
            )

    def collate_items(self, items):
        if self.store is None:
            raise RuntimeError("No GR00T training feature store configured.")
        histories = [
            self.store.lookup(
                _strict_int(frame["episode_index"], "episode_index"),
                _strict_int(frame["frame_index"], "frame_index"),
            )
            for frame in items
        ]
        result = super().collate_items(items)
        stacked = MemorySnapshot.stack(histories)
        result["model_kwargs"] = {
            "memory_inputs": _snapshot_to_tensors(stacked, self.memory_config, len(items))
        }
        return result


class MemoryDataAdapter(GrootDataAdapter):
    def __init__(self, config, root_config, memory_config, *, processor=None, mode=None):
        self.config = config
        self.memory_config = memory_config
        self.pipeline = MemoryPipeline(
            root_config, config, memory_config, processor=processor, mode=mode
        )

    def encode_train_batch(self, raw_batch, device=None):
        result = super().encode_train_batch(raw_batch, device=device)
        batch_size = int(result["action_input"]["action"].shape[0])
        raw_memory = None
        if isinstance(raw_batch, dict):
            raw_memory = raw_batch.get("memory")
            if raw_memory is None:
                raw_memory = result.get("model_kwargs", {}).get("memory_inputs")
        else:
            raw_memory = result.get("model_kwargs", {}).get("memory_inputs")
        if raw_memory is None:
            raise ValueError("GR00T Memory training batch is missing memory_inputs.")
        result["model_kwargs"] = {
            "memory_inputs": _validate_tensor_memory_inputs(
                raw_memory, self.memory_config, batch_size, device=device
            )
        }
        return result

    def _history(self, observation) -> MemorySnapshot:
        if not isinstance(observation, MemoryObservationBatch) or observation.memory is None:
            raise ValueError(
                "Memory inference requires a MemoryObservationBatch from MemorySession."
            )
        observation.validate()
        return observation.memory.validate(self.memory_config, observation.batch_size)

    def encode_observation(self, observation) -> EncodedObservation:
        history = self._history(observation)
        base = super().encode_observation(observation)
        tensors = _snapshot_to_tensors(history, self.memory_config, observation.batch_size)
        return EncodedObservation(
            base.vl_input,
            base.action_input,
            base.raw_state,
            {"memory_inputs": tensors},
        )
