from __future__ import annotations

import torch

from dobot_nexus.core.contracts import ObservationBatch, PolicyOutput
from dobot_nexus.models.base import BaseDataAdapter

from .data import EncodedObservation, GrootPipeline


def move_inputs(inputs: dict[str, torch.Tensor | int], device, compute_dtype=None):
    moved = {}
    for key, value in inputs.items():
        if torch.is_tensor(value):
            dtype = compute_dtype if value.is_floating_point() else None
            value = value.to(device=device, dtype=dtype, non_blocking=True)
        moved[key] = value
    return moved


def move_model_kwargs(kwargs: dict | None, device, compute_dtype=None) -> dict:
    if not kwargs:
        return {}

    def move_value(value):
        if torch.is_tensor(value):
            dtype = compute_dtype if value.is_floating_point() else None
            return value.to(device=device, dtype=dtype, non_blocking=True)
        if isinstance(value, tuple):
            return tuple(move_value(v) for v in value)
        if isinstance(value, list):
            return [move_value(v) for v in value]
        if isinstance(value, dict):
            return {k: move_value(v) for k, v in value.items()}
        return value

    return {key: move_value(value) for key, value in kwargs.items()}


class GrootDataAdapter(BaseDataAdapter):
    def __init__(self, config, root_config, *, processor=None, mode=None):
        self.config = config
        self.pipeline = GrootPipeline(root_config, config, processor=processor, mode=mode)

    def encode_train_batch(self, raw_batch, device=None):
        if isinstance(raw_batch, dict) and "vl_input" in raw_batch:
            batch = raw_batch
        else:
            items = [raw_batch] if isinstance(raw_batch, dict) else raw_batch
            batch = self.pipeline.collate_items(items)
        result = dict(
            vl_input=move_inputs(batch["vl_input"], device),
            action_input=move_inputs(batch["action_input"], device),
            raw_state=batch["raw_state"],
        )
        if batch.get("model_kwargs"):
            result["model_kwargs"] = move_model_kwargs(batch["model_kwargs"], device)
        return result

    def encode_observation(self, observation: ObservationBatch) -> EncodedObservation:
        obs = ObservationBatch.from_value(observation)
        missing = set(self.config.camera_names) - obs.images.keys()
        if missing:
            raise KeyError(f"Missing GR00T cameras: {sorted(missing)}")
        return EncodedObservation(**self.pipeline.encode_observation(obs))

    def move_encoded(self, encoded, device, compute_dtype=None):
        return EncodedObservation(
            move_inputs(encoded.vl_input, device, compute_dtype),
            move_inputs(encoded.action_input, device, compute_dtype),
            encoded.raw_state,
            move_model_kwargs(encoded.model_kwargs, device, compute_dtype),
        )

    def decode_actions(self, raw_actions, *, aux=None) -> PolicyOutput:
        if aux is None or "raw_state" not in aux:
            raise ValueError("GR00T action decoding requires aux['raw_state']")
        return PolicyOutput(actions=self.pipeline.decode_actions(raw_actions, aux["raw_state"]))
