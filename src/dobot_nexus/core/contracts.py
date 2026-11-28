from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from dobot_nexus.core.rl_contracts import EncodedActionBatch as EncodedActionBatch
from dobot_nexus.core.rl_contracts import RLFeatureBatch as RLFeatureBatch
from dobot_nexus.core.rl_contracts import RLFeatureSpec as RLFeatureSpec

RTC_MODES = ("off", "auto", "prefix", "guided", "blend")
RTC_SCHEDULES = ("exp", "linear", "ones", "zeros")


def _as_numpy(value: Any) -> np.ndarray:
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(value)


@dataclass
class ObservationBatch:
    """Canonical runtime observation accepted by every policy."""

    images: dict[str, np.ndarray]
    state: np.ndarray
    prompt: list[str]
    env_ids: list[str] | None = None
    timestamps: np.ndarray | None = None
    # Per-observation boolean control signals; their semantics belong to algorithms.
    control: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def from_value(cls, value: ObservationBatch | dict[str, Any]) -> ObservationBatch:
        if isinstance(value, cls):
            observation = value
        elif isinstance(value, dict):
            raw_prompt = value.get("prompt", value.get("prompts"))
            if isinstance(raw_prompt, str):
                raw_prompt = [raw_prompt]
            observation = cls(
                images={
                    key: _as_numpy(item)
                    for key, item in dict(value.get("images", {})).items()
                },
                state=_as_numpy(value.get("state")),
                prompt=list(raw_prompt or []),
                env_ids=value.get("env_ids"),
                timestamps=(
                    _as_numpy(value["timestamps"]) if value.get("timestamps") is not None else None
                ),
                control=dict(value.get("control", {})),
            )
        else:
            raise TypeError(f"Observation must be ObservationBatch or dict, got {type(value)!r}.")
        return observation.validate()

    def validate(self) -> ObservationBatch:
        state = _as_numpy(self.state)
        if state.ndim == 1:
            state = state[None, :]
        if state.ndim != 2:
            raise ValueError(f"state must have shape [D] or [B,D], got {state.shape}.")
        if not np.issubdtype(state.dtype, np.floating):
            state = state.astype(np.float32)
        state = np.ascontiguousarray(state, dtype=np.float32)
        if not np.isfinite(state).all():
            raise ValueError("state contains non-finite values.")
        batch_size = state.shape[0]

        if len(self.prompt) != batch_size:
            raise ValueError(
                "prompt must contain one string per observation: "
                f"{len(self.prompt)} != {batch_size}."
            )
        if any(not isinstance(item, str) or not item.strip() for item in self.prompt):
            raise ValueError("Every prompt must be a non-empty string.")

        images: dict[str, np.ndarray] = {}
        for name, raw_image in self.images.items():
            image = _as_numpy(raw_image)
            if image.ndim == 3:
                image = image[None, ...]
            if image.ndim != 4 or image.shape[-1] != 3:
                raise ValueError(
                    f"images[{name!r}] must be HWC or BHWC RGB, got {image.shape}."
                )
            if image.shape[0] != batch_size:
                raise ValueError(
                    f"images[{name!r}] batch {image.shape[0]} does not match state "
                    f"batch {batch_size}."
                )
            if image.dtype != np.uint8:
                raise TypeError(f"images[{name!r}] must use uint8, got {image.dtype}.")
            images[name] = np.ascontiguousarray(image)
        if not images:
            raise ValueError("At least one camera image is required.")

        if self.env_ids is not None:
            if isinstance(self.env_ids, np.ndarray):
                self.env_ids = self.env_ids.tolist()
            if (
                isinstance(self.env_ids, (str, bytes)) or not isinstance(self.env_ids, Sequence)
                or len(self.env_ids) != batch_size
                or not all(isinstance(item, str) for item in self.env_ids)
            ):
                raise ValueError("env_ids must contain one string per observation.")
            self.env_ids = list(self.env_ids)
        if self.timestamps is not None:
            times = _as_numpy(self.timestamps)
            if (times.shape != (batch_size,) or times.dtype.kind not in "iuf"
                    or not np.isfinite(times).all()):
                raise ValueError("timestamps must contain one finite numeric value per observation.")
            self.timestamps = times
        control = {}
        for name, raw in self.control.items():
            signal = _as_numpy(raw)
            if not isinstance(name, str) or not name or signal.shape != (batch_size,) or signal.dtype != np.bool_:
                raise ValueError("Observation control signals require a nonempty name and bool [B] values.")
            control[name] = np.ascontiguousarray(signal).copy()
        self.control = control
        self.images = images
        self.state = state
        return self

    @property
    def batch_size(self) -> int:
        return int(self.state.shape[0])


@dataclass(frozen=True)
class RTCGuidanceOptions:
    """Per-request Real-Time Chunking (RTC) conditioning and guidance options."""

    mode: str = "auto"
    prefix_actions: np.ndarray | None = None
    inference_delay: int = 0
    execution_horizon: int | None = None
    prefix_schedule: str = "exp"
    max_guidance_weight: float = 10.0

    def __post_init__(self) -> None:
        # PyYAML parses unquoted `off` as boolean False; normalize it like runtime.autocast.
        raw_mode = "off" if self.mode is False else self.mode
        if isinstance(raw_mode, bool) or not isinstance(raw_mode, str):
            raise ValueError(
                f"RTCGuidanceOptions.mode must be one of {RTC_MODES}, got {self.mode!r}."
            )
        normalized_mode = raw_mode.lower()
        if normalized_mode not in RTC_MODES:
            raise ValueError(
                f"RTCGuidanceOptions.mode must be one of {RTC_MODES}, got {self.mode!r}."
            )
        object.__setattr__(self, "mode", normalized_mode)

        if isinstance(self.prefix_schedule, bool) or not isinstance(self.prefix_schedule, str):
            raise ValueError(
                f"RTCGuidanceOptions.prefix_schedule must be one of {RTC_SCHEDULES}, "
                f"got {self.prefix_schedule!r}."
            )
        normalized_schedule = self.prefix_schedule.lower()
        if normalized_schedule not in RTC_SCHEDULES:
            raise ValueError(
                f"RTCGuidanceOptions.prefix_schedule must be one of {RTC_SCHEDULES}, "
                f"got {self.prefix_schedule!r}."
            )
        object.__setattr__(self, "prefix_schedule", normalized_schedule)

        if type(self.inference_delay) is not int or self.inference_delay < 0:
            raise ValueError(
                "RTCGuidanceOptions.inference_delay must be a non-negative integer, "
                f"got {self.inference_delay!r}."
            )
        if self.execution_horizon is not None and (
            type(self.execution_horizon) is not int or self.execution_horizon <= 0
        ):
            raise ValueError(
                "RTCGuidanceOptions.execution_horizon must be a positive integer when set, "
                f"got {self.execution_horizon!r}."
            )
        if isinstance(self.max_guidance_weight, bool) or not isinstance(
            self.max_guidance_weight, int | float | np.floating
        ):
            raise ValueError(
                "RTCGuidanceOptions.max_guidance_weight must be a positive float, "
                f"got {self.max_guidance_weight!r}."
            )
        weight = float(self.max_guidance_weight)
        if not np.isfinite(weight) or weight <= 0.0:
            raise ValueError(
                "RTCGuidanceOptions.max_guidance_weight must be finite and positive, "
                f"got {self.max_guidance_weight!r}."
            )
        object.__setattr__(self, "max_guidance_weight", weight)

        if self.prefix_actions is not None:
            prefix = _as_numpy(self.prefix_actions)
            if prefix.ndim == 2:
                prefix = prefix[None, ...]
            if prefix.ndim != 3:
                raise ValueError(
                    "RTCGuidanceOptions.prefix_actions must have shape [L,A] or [B,L,A], "
                    f"got {prefix.shape}."
                )
            if prefix.shape[0] <= 0 or prefix.shape[2] <= 0:
                raise ValueError(
                    "RTCGuidanceOptions.prefix_actions batch and action_dim must be positive, "
                    f"got {prefix.shape}."
                )
            if prefix.dtype == np.bool_ or not (
                np.issubdtype(prefix.dtype, np.floating)
                or np.issubdtype(prefix.dtype, np.integer)
            ):
                raise TypeError(
                    "RTCGuidanceOptions.prefix_actions must use a numeric array dtype, "
                    f"got {prefix.dtype}."
                )
            prefix = np.ascontiguousarray(prefix, dtype=np.float32).copy()
            if prefix.size > 0 and not np.isfinite(prefix).all():
                raise ValueError("RTCGuidanceOptions.prefix_actions contains non-finite values.")
            prefix.setflags(write=False)
            object.__setattr__(self, "prefix_actions", prefix)

    @property
    def active(self) -> bool:
        return (
            self.mode != "off"
            and self.prefix_actions is not None
            and self.prefix_actions.shape[1] > 0
        )


@dataclass(frozen=True)
class SamplingOptions:
    seed: int | None = None
    noise: Any | None = None
    num_steps: int | None = None
    deterministic: bool = False
    collect_timing: bool = True
    rtc: RTCGuidanceOptions | None = None

    def __post_init__(self) -> None:
        if self.rtc is not None and not isinstance(self.rtc, RTCGuidanceOptions):
            if isinstance(self.rtc, dict):
                object.__setattr__(self, "rtc", RTCGuidanceOptions(**self.rtc))
            else:
                raise TypeError(
                    "SamplingOptions.rtc must be RTCGuidanceOptions or dict, "
                    f"got {type(self.rtc)!r}."
                )


@dataclass
class PolicyOutput:
    actions: np.ndarray
    valid_mask: np.ndarray | None = None
    timing: dict[str, float] = field(default_factory=dict)
    aux: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        actions = _as_numpy(self.actions)
        if actions.ndim == 2:
            actions = actions[None, ...]
        if actions.ndim != 3:
            raise ValueError(f"actions must have shape [B,H,A], got {actions.shape}.")
        self.actions = np.ascontiguousarray(actions, dtype=np.float32)
        if not all(self.actions.shape) or not np.isfinite(self.actions).all():
            raise ValueError(
                "actions must have nonempty dimensions and contain only finite values."
            )
        if self.valid_mask is not None:
            mask = _as_numpy(self.valid_mask)
            if mask.shape != self.actions.shape[:2] or mask.dtype != np.bool_:
                raise ValueError("valid_mask must be boolean with shape [B,H].")
            self.valid_mask = np.ascontiguousarray(mask)


@dataclass(frozen=True)
class PolicySpec:
    model_name: str
    implementation: str
    camera_names: tuple[str, ...]
    state_dim: int
    action_dim: int
    action_horizon: int
    image_size: tuple[int, int] = (224, 224)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "implementation": self.implementation,
            "camera_names": list(self.camera_names),
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "action_horizon": self.action_horizon,
            "image_size": list(self.image_size),
        }


@dataclass
class TrainOutput:
    loss: Any
    metrics: dict[str, Any] = field(default_factory=dict)
    aux: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainResult:
    run_dir: str
    checkpoint: str
    global_step: int
    metrics: dict[str, float]
