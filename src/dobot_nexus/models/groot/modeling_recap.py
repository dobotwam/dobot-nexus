"""Native GR00T-N1.7 RECAP policy module conditioned on offline advantage labels."""

from __future__ import annotations

from dataclasses import asdict

from dobot_nexus.algorithms.recap.conditioning import NEGATIVE_TAG, POSITIVE_TAG, select_condition
from dobot_nexus.algorithms.recap.configuration import validate_policy_config

from .configuration_recap import resolve_policy_config
from .data.recap import route_vl_input
from .data_adapter_groot import move_inputs
from .data_adapter_recap import ReCapDataAdapter
from .modeling_groot import GrootModel


class GrootReCapModel(GrootModel):
    """GR00T-N1.7 flow-matching policy conditioned on Dobot ACP advantage labels."""

    _adapter_type = ReCapDataAdapter

    def __init__(self, config, *, mode: str, core_model=None, processor=None):
        resolved = resolve_policy_config(config, mode=mode)
        resolved["task"] = mode
        self.recap_config = validate_policy_config(resolved)
        super().__init__(resolved, mode=mode, core_model=core_model, processor=processor)
        if mode == "train":
            self._record_config(config)

    def training_step(self, batch):
        device = next(self.core_model.parameters()).device
        positive = batch["positive"].to(device=device, non_blocking=True)
        cond_ids = batch["condition_input_ids"].to(device=device, non_blocking=True)
        cond_mask = batch["condition_attention_mask"].to(device=device, non_blocking=True)
        vl_on_device = move_inputs(batch["vl_input"], device)
        use_condition = select_condition(
            positive, unconditional_prob=self.recap_config.unconditional_prob
        )
        routed_vl = route_vl_input(vl_on_device, cond_ids, cond_mask, use_condition)
        output = super().training_step({**batch, "vl_input": routed_vl})
        output.metrics.update(
            recap_positive_fraction=positive.float().mean().detach(),
            recap_conditioned_fraction=use_condition.float().mean().detach(),
        )
        return output

    def _record_config(self, config) -> None:
        super()._record_config(config)
        config.setdefault("model", {})["recap"] = asdict(self.recap_config)

    def artifact_metadata(self) -> dict:
        metadata = super().artifact_metadata()
        metadata["recap"] = {
            **asdict(self.recap_config),
            "positive_tag": POSITIVE_TAG,
            "negative_tag": NEGATIVE_TAG,
            "default_condition": "base",
        }
        labels = self.adapter.pipeline.labels
        if labels is not None:
            metadata["recap_annotations"] = {
                key: labels.manifest[key]
                for key in (
                    "dataset_signature",
                    "dataset_id",
                    "outcome_signature",
                    "return_scale",
                    "value_checkpoint_id",
                    "thresholds",
                    "advantage_config",
                    "dataset_type",
                )
            }
        return metadata
