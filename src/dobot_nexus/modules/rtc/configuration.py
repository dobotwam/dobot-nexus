"""Model-agnostic configuration contracts for Training-Time and Inference-Time RTC."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

from dobot_nexus.core.contracts import (
    RTC_MODES,
    RTC_SCHEDULES,
    _require_choice,
    _require_float,
    _require_int,
)

INFER_RTC_MODES = RTC_MODES
PREFIX_SCHEDULES = RTC_SCHEDULES
DELAY_DISTRIBUTIONS = ("exp", "uniform", "constant")


def _require_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean, got {value!r}.")
    return value


def _from_mapping(cls, raw, action_horizon, *, label, name):
    if raw is None:
        result = cls()
    elif isinstance(raw, cls):
        result = raw
    elif isinstance(raw, Mapping):
        unknown = sorted(set(raw) - {field.name for field in fields(cls)})
        if unknown:
            raise ValueError(f"Unknown {label} RTC configuration keys: {unknown}.")
        result = cls(**raw)
    else:
        raise TypeError(f"{name} configuration must be a mapping, got {type(raw)!r}.")
    if action_horizon is not None:
        result.validate_horizon(action_horizon)
    return result


@dataclass(frozen=True)
class TrainRTCConfig:
    """Training-Time Action Conditioning (TTAC / Training-Time RTC) configuration."""

    enabled: bool = False
    max_delay: int = 10
    delay_distribution: str = "exp"
    exp_decay: float = 0.35
    zero_delay_prob: float = 0.2

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "rtc.enabled")
        _require_int(self.max_delay, "rtc.max_delay")
        dist = _require_choice(
            self.delay_distribution, "rtc.delay_distribution", DELAY_DISTRIBUTIONS
        )
        object.__setattr__(self, "delay_distribution", dist)
        decay = _require_float(self.exp_decay, "rtc.exp_decay", minimum=0.0)
        if dist == "exp" and decay <= 0.0:
            raise ValueError(
                f"rtc.exp_decay must be positive when distribution='exp', got {decay}."
            )
        object.__setattr__(self, "exp_decay", decay)
        zero_prob = _require_float(self.zero_delay_prob, "rtc.zero_delay_prob", minimum=0.0)
        if zero_prob >= 1.0 and self.enabled and self.max_delay > 0:
            raise ValueError(
                "rtc.zero_delay_prob must be in [0.0, 1.0) when RTC training is enabled with "
                f"max_delay > 0, got {zero_prob}."
            )
        if zero_prob > 1.0:
            raise ValueError(f"rtc.zero_delay_prob must be <= 1.0, got {zero_prob}.")
        object.__setattr__(self, "zero_delay_prob", zero_prob)

    def validate_horizon(self, action_horizon: int) -> None:
        horizon = _require_int(action_horizon, "action_horizon", minimum=1)
        if self.enabled and self.max_delay >= horizon:
            raise ValueError(
                f"rtc.max_delay ({self.max_delay}) must be strictly less than "
                f"action_horizon ({horizon}) so at least one postfix action receives loss."
            )

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, Any] | TrainRTCConfig | None,
        *,
        action_horizon: int | None = None,
    ) -> TrainRTCConfig:
        return _from_mapping(cls, raw, action_horizon, label="training", name="rtc")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class InferRTCConfig:
    """Inference-Time and Session-Level Real-Time Chunking configuration."""

    enabled: bool = False
    mode: str = "auto"
    inference_delay: int | None = None
    execution_horizon: int = 16
    prefix_schedule: str = "exp"
    max_guidance_weight: float = 10.0
    control_hz: float = 20.0
    delay_percentile: float = 0.95
    delay_margin_steps: int = 1
    max_delay_steps: int | None = None
    async_execution: bool = False
    prefetch_threshold: int | None = None

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "inference.rtc.enabled")
        _require_bool(self.async_execution, "inference.rtc.async_execution")
        mode = _require_choice(self.mode, "inference.rtc.mode", INFER_RTC_MODES)
        schedule = _require_choice(
            self.prefix_schedule, "inference.rtc.prefix_schedule", PREFIX_SCHEDULES
        )
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "prefix_schedule", schedule)

        if self.inference_delay is not None:
            _require_int(self.inference_delay, "inference.rtc.inference_delay")
        _require_int(self.execution_horizon, "inference.rtc.execution_horizon", minimum=1)
        weight = _require_float(
            self.max_guidance_weight, "inference.rtc.max_guidance_weight", positive=True
        )
        hz = _require_float(self.control_hz, "inference.rtc.control_hz", positive=True)
        object.__setattr__(self, "max_guidance_weight", weight)
        object.__setattr__(self, "control_hz", hz)
        pct = _require_float(self.delay_percentile, "inference.rtc.delay_percentile", minimum=0.0)
        if pct > 1.0:
            raise ValueError(f"inference.rtc.delay_percentile must be in [0, 1], got {pct}.")
        object.__setattr__(self, "delay_percentile", pct)

        _require_int(self.delay_margin_steps, "inference.rtc.delay_margin_steps")
        if self.max_delay_steps is not None:
            _require_int(self.max_delay_steps, "inference.rtc.max_delay_steps")
        if self.prefetch_threshold is not None:
            _require_int(self.prefetch_threshold, "inference.rtc.prefetch_threshold", minimum=1)

    def validate_horizon(self, action_horizon: int) -> None:
        horizon = _require_int(action_horizon, "action_horizon", minimum=1)
        if not self.enabled:
            return
        if self.execution_horizon > horizon:
            raise ValueError(
                f"inference.rtc.execution_horizon ({self.execution_horizon}) cannot exceed "
                f"action_horizon ({horizon})."
            )
        for name in ("inference_delay", "max_delay_steps", "prefetch_threshold"):
            value = getattr(self, name)
            if value is not None and value >= horizon:
                raise ValueError(
                    f"inference.rtc.{name} ({value}) must be < action_horizon ({horizon})."
                )

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, Any] | InferRTCConfig | None,
        *,
        action_horizon: int | None = None,
    ) -> InferRTCConfig:
        return _from_mapping(cls, raw, action_horizon, label="inference", name="inference.rtc")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def restore_artifact_rtc_config(
    model_cfg: Any,
    trained_model_cfg: Mapping[str, Any],
    manifest_model_cfg: Mapping[str, Any],
) -> TrainRTCConfig:
    """Validate and restore training-time RTC capability from an Artifact.

    Ensures manifest and saved training config agree on ``model.rtc`` and rejects
    conflicting ``model.rtc`` overrides in inference configs (runtime RTC mode
    selection belongs in ``inference.rtc``).
    """
    trained_rtc = TrainRTCConfig.from_mapping(trained_model_cfg.get("rtc"))
    if "rtc" in manifest_model_cfg:
        manifest_rtc = TrainRTCConfig.from_mapping(manifest_model_cfg.get("rtc"))
        if manifest_rtc != trained_rtc:
            raise ValueError("Artifact model.rtc disagrees with its saved configuration.")
    elif trained_rtc.enabled:
        raise ValueError("Artifact model.rtc disagrees with its saved configuration.")

    if "rtc" in model_cfg and model_cfg.get("rtc") is not None:
        configured_rtc = TrainRTCConfig.from_mapping(model_cfg.get("rtc"))
        if configured_rtc != trained_rtc:
            raise ValueError(
                "Inference model.rtc does not match artifact training configuration; "
                "configure runtime RTC behavior via inference.rtc instead."
            )

    if "rtc" in trained_model_cfg or "rtc" in manifest_model_cfg or trained_rtc.enabled:
        model_cfg["rtc"] = trained_rtc.to_dict()
    else:
        model_cfg.pop("rtc", None)
    return trained_rtc
