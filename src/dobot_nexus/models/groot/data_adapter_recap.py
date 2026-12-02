"""RECAP data adapter binding advantage-conditioned prompts to GR00T-N1.7."""

from __future__ import annotations

import torch

from dobot_nexus.algorithms.recap.configuration import resolve_inference_config
from dobot_nexus.core.contracts import ObservationBatch

from .data.pipeline import EncodedObservation
from .data.recap import ReCapPipeline
from .data_adapter_groot import GrootDataAdapter, move_inputs, move_model_kwargs


class ReCapDataAdapter(GrootDataAdapter):
    def __init__(self, config, root_config, *, processor=None, mode=None):
        self.config = config
        self.pipeline = ReCapPipeline(root_config, config, processor=processor, mode=mode)
        self.condition = resolve_inference_config(root_config).condition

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
        batch_size = int(result["action_input"]["action"].shape[0])
        for key, dtype in (
            ("positive", torch.bool),
            ("condition_input_ids", torch.int64),
            ("condition_attention_mask", torch.bool),
        ):
            value = batch.get(key)
            if not isinstance(value, torch.Tensor) or value.dtype != dtype:
                raise ValueError(f"RECAP batch {key} must have dtype {dtype}.")
            result[key] = (
                value.to(device=device, non_blocking=True) if device is not None else value
            )
        if result["positive"].shape != (batch_size,):
            raise ValueError("RECAP positive must be bool[B].")
        expected_tokens = result["vl_input"]["input_ids"].shape
        if (
            result["condition_input_ids"].shape != expected_tokens
            or result["condition_attention_mask"].shape != expected_tokens
        ):
            raise ValueError(
                "RECAP condition token tensors must match vl_input['input_ids'] shape."
            )
        return result

    def encode_observation(self, observation: ObservationBatch) -> EncodedObservation:
        obs = ObservationBatch.from_value(observation)
        missing = set(self.config.camera_names) - obs.images.keys()
        if missing:
            raise KeyError(f"Missing GR00T cameras: {sorted(missing)}")
        return EncodedObservation(
            **self.pipeline.encode_conditioned_observation(obs, self.condition)
        )
