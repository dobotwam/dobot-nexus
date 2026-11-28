"""Model-agnostic configuration contracts for Training-Time and Inference-Time RTC."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

DELAY_DISTRIBUTIONS = ("exp", "uniform", "constant")
INFER_RTC_MODES = ("off", "auto", "prefix", "guided", "blend")
PREFIX_SCHEDULES = ("exp", "linear", "ones", "zeros")

_TRAIN_KEYS = frozenset(
    {"enabled", "max_delay", "delay_distribution", "exp_decay", "zero_delay_prob"}
)
_INFER_KEYS = frozenset(
    {
        "enabled",
        "mode",
        "inference_delay",
        "execution_horizon",
        "prefix_schedule",
        "max_guidance_weight",
        "control_hz",
        "delay_percentile",
        "delay_margin_steps",
        "max_delay_steps",
        "async_execution",
        "prefetch_threshold",
    }
)


def _require_bool(value: Any, *, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean, got {value!r}.")
    return value


def _require_int(value: Any, *, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        bound = "positive" if minimum == 1 else f">= {minimum}"
        raise ValueError(f"{name} must be an integer {bound}, got {value!r}.")
    return value


def _require_float(value: Any, *, name: str, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a float, got {value!r}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}.")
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
        _require_bool(self.enabled, name="rtc.enabled")
        _require_int(self.max_delay, name="rtc.max_delay", minimum=0)
        if isinstance(self.delay_distribution, bool) or not isinstance(
            self.delay_distribution, str
        ):
            raise ValueError(
                f"rtc.delay_distribution must be one of {DELAY_DISTRIBUTIONS}, "
                f"got {self.delay_distribution!r}."
            )
        dist = self.delay_distribution.lower()
        if dist not in DELAY_DISTRIBUTIONS:
            raise ValueError(
                f"rtc.delay_distribution must be one of {DELAY_DISTRIBUTIONS}, "
                f"got {self.delay_distribution!r}."
            )
        object.__setattr__(self, "delay_distribution", dist)
        decay = _require_float(self.exp_decay, name="rtc.exp_decay", minimum=0.0)
        if dist == "exp" and decay <= 0.0:
            raise ValueError(
                f"rtc.exp_decay must be positive when distribution='exp', got {decay}."
            )
        object.__setattr__(self, "exp_decay", decay)
        zero_prob = _require_float(self.zero_delay_prob, name="rtc.zero_delay_prob", minimum=0.0)
        if zero_prob >= 1.0 and self.enabled and self.max_delay > 0:
            raise ValueError(
                "rtc.zero_delay_prob must be in [0.0, 1.0) when RTC training is enabled with "
                f"max_delay > 0, got {zero_prob}."
            )
        if zero_prob > 1.0:
            raise ValueError(f"rtc.zero_delay_prob must be <= 1.0, got {zero_prob}.")
        object.__setattr__(self, "zero_delay_prob", zero_prob)

    def validate_horizon(self, action_horizon: int) -> None:
        horizon = _require_int(action_horizon, name="action_horizon", minimum=1)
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
        if isinstance(raw, cls):
            result = raw
        elif raw is None:
            result = cls()
        elif isinstance(raw, Mapping):
            unknown = sorted(set(raw) - _TRAIN_KEYS)
            if unknown:
                raise ValueError(f"Unknown training RTC configuration keys: {unknown}.")
            result = cls(**dict(raw))
        else:
            raise TypeError(f"rtc configuration must be a mapping, got {type(raw)!r}.")
        if action_horizon is not None:
            result.validate_horizon(action_horizon)
        return result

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
        _require_bool(self.enabled, name="inference.rtc.enabled")
        _require_bool(self.async_execution, name="inference.rtc.async_execution")
        # PyYAML parses unquoted `mode: off` as boolean False; handle like runtime.autocast.
        raw_mode = "off" if self.mode is False else self.mode
        if isinstance(raw_mode, bool) or not isinstance(raw_mode, str):
            raise ValueError(
                f"inference.rtc.mode must be one of {INFER_RTC_MODES}, got {self.mode!r}."
            )
        mode = raw_mode.lower()
        if mode not in INFER_RTC_MODES:
            raise ValueError(
                f"inference.rtc.mode must be one of {INFER_RTC_MODES}, got {self.mode!r}."
            )
        object.__setattr__(self, "mode", mode)

        if isinstance(self.prefix_schedule, bool) or not isinstance(self.prefix_schedule, str):
            raise ValueError(
                f"inference.rtc.prefix_schedule must be one of {PREFIX_SCHEDULES}, "
                f"got {self.prefix_schedule!r}."
            )
        schedule = self.prefix_schedule.lower()
        if schedule not in PREFIX_SCHEDULES:
            raise ValueError(
                f"inference.rtc.prefix_schedule must be one of {PREFIX_SCHEDULES}, "
                f"got {self.prefix_schedule!r}."
            )
        object.__setattr__(self, "prefix_schedule", schedule)

        if self.inference_delay is not None:
            _require_int(self.inference_delay, name="inference.rtc.inference_delay", minimum=0)
        _require_int(self.execution_horizon, name="inference.rtc.execution_horizon", minimum=1)
        weight = _require_float(
            self.max_guidance_weight, name="inference.rtc.max_guidance_weight"
        )
        if weight <= 0.0:
            raise ValueError(
                "inference.rtc.max_guidance_weight must be positive, "
                f"got {self.max_guidance_weight!r}."
            )
        object.__setattr__(self, "max_guidance_weight", weight)

        hz = _require_float(self.control_hz, name="inference.rtc.control_hz")
        if hz <= 0.0:
            raise ValueError(f"inference.rtc.control_hz must be positive, got {self.control_hz!r}.")
        object.__setattr__(self, "control_hz", hz)

        pct = _require_float(
            self.delay_percentile, name="inference.rtc.delay_percentile", minimum=0.0
        )
        if pct > 1.0:
            raise ValueError(f"inference.rtc.delay_percentile must be in [0, 1], got {pct}.")
        object.__setattr__(self, "delay_percentile", pct)

        _require_int(self.delay_margin_steps, name="inference.rtc.delay_margin_steps", minimum=0)
        if self.max_delay_steps is not None:
            _require_int(self.max_delay_steps, name="inference.rtc.max_delay_steps", minimum=0)
        if self.prefetch_threshold is not None:
            _require_int(
                self.prefetch_threshold, name="inference.rtc.prefetch_threshold", minimum=1
            )

    def validate_horizon(self, action_horizon: int) -> None:
        horizon = _require_int(action_horizon, name="action_horizon", minimum=1)
        if self.enabled:
            if self.inference_delay is not None and self.inference_delay >= horizon:
                raise ValueError(
                    f"inference.rtc.inference_delay ({self.inference_delay}) must be < "
                    f"action_horizon ({horizon})."
                )
            if self.execution_horizon > horizon:
                raise ValueError(
                    f"inference.rtc.execution_horizon ({self.execution_horizon}) cannot exceed "
                    f"action_horizon ({horizon})."
                )
            if self.max_delay_steps is not None and self.max_delay_steps >= horizon:
                raise ValueError(
                    f"inference.rtc.max_delay_steps ({self.max_delay_steps}) must be < "
                    f"action_horizon ({horizon})."
                )
            if self.prefetch_threshold is not None and self.prefetch_threshold >= horizon:
                raise ValueError(
                    f"inference.rtc.prefetch_threshold ({self.prefetch_threshold}) must be < "
                    f"action_horizon ({horizon})."
                )

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, Any] | InferRTCConfig | None,
        *,
        action_horizon: int | None = None,
    ) -> InferRTCConfig:
        if isinstance(raw, cls):
            result = raw
        elif raw is None:
            result = cls()
        elif isinstance(raw, Mapping):
            unknown = sorted(set(raw) - _INFER_KEYS)
            if unknown:
                raise ValueError(f"Unknown inference RTC configuration keys: {unknown}.")
            result = cls(**dict(raw))
        else:
            raise TypeError(f"inference.rtc configuration must be a mapping, got {type(raw)!r}.")
        if action_horizon is not None:
            result.validate_horizon(action_horizon)
        return result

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
