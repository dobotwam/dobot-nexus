"""Torch-free NumPy prefix weight schedules and universal action-chunk soft blending."""

from __future__ import annotations

import math

import numpy as np

from dobot_nexus.core.contracts import PolicyOutput, RTCGuidanceOptions

from .configuration import PREFIX_SCHEDULES


def numpy_prefix_weights(
    inference_delay: int,
    execution_horizon: int,
    action_horizon: int,
    *,
    schedule: str = "exp",
) -> np.ndarray:
    """Compute float32[action_horizon] soft-mask prefix weights without importing Torch."""
    if action_horizon <= 0:
        raise ValueError(f"action_horizon must be positive, got {action_horizon}.")
    if inference_delay < 0 or execution_horizon < 0:
        raise ValueError(
            f"inference_delay ({inference_delay}) and execution_horizon ({execution_horizon}) "
            "must be non-negative."
        )
    normalized_schedule = str(schedule).lower()
    if normalized_schedule not in PREFIX_SCHEDULES:
        raise ValueError(
            f"schedule must be one of {PREFIX_SCHEDULES}, got {schedule!r}."
        )
    end = min(int(execution_horizon), int(action_horizon))
    start = min(int(inference_delay), end)
    weights = np.zeros(action_horizon, dtype=np.float32)
    weights[:start] = 1.0
    if normalized_schedule == "ones":
        weights[start:end] = 1.0
    elif normalized_schedule != "zeros" and end > start:
        lin = np.linspace(1.0, 0.0, end - start + 2, dtype=np.float64)[1:-1]
        if normalized_schedule == "exp":
            lin = lin * np.expm1(lin) / (math.e - 1.0)
        weights[start:end] = lin
    return weights


def blend_action_chunks(
    new_actions: np.ndarray,
    prefix_actions: np.ndarray | None,
    *,
    inference_delay: int,
    execution_horizon: int,
    schedule: str = "exp",
) -> np.ndarray:
    """Universal model-agnostic soft-mask chunk blending in public robot action space [B, H, A]."""
    actions = np.ascontiguousarray(new_actions, dtype=np.float32)
    if actions.ndim != 3:
        raise ValueError(f"new_actions must have shape [B,H,A], got {actions.shape}.")
    if prefix_actions is None:
        return actions.copy()
    prefix = np.asarray(prefix_actions, dtype=np.float32)
    if prefix.ndim == 2:
        prefix = prefix[None, ...]
    if prefix.ndim != 3 or prefix.shape[1] == 0:
        return actions.copy()
    batch_size, horizon, action_dim = actions.shape
    if prefix.shape[0] == 1 and batch_size > 1:
        prefix = np.broadcast_to(prefix, (batch_size, prefix.shape[1], prefix.shape[2]))
    if prefix.shape[0] != batch_size or prefix.shape[2] != action_dim:
        raise ValueError(
            f"prefix_actions {prefix.shape} is incompatible with actions {actions.shape}."
        )
    eff_horizon = min(int(execution_horizon), int(prefix.shape[1]), horizon)
    if eff_horizon <= 0:
        return actions.copy()
    eff_delay = min(max(int(inference_delay), 0), eff_horizon)
    weights = numpy_prefix_weights(
        eff_delay,
        eff_horizon,
        horizon,
        schedule=schedule,
    )[:, None]
    result = actions.copy()
    w_slice = weights[None, :eff_horizon, :]
    result[:, :eff_horizon, :] = (
        w_slice * prefix[:, :eff_horizon, :] + (1.0 - w_slice) * result[:, :eff_horizon, :]
    )
    return np.ascontiguousarray(result, dtype=np.float32)


def apply_rtc_blend(output: PolicyOutput, rtc: RTCGuidanceOptions, action_horizon: int) -> None:
    """Blend a decoded model output and record the effective RTC settings."""
    horizon = min(rtc.execution_horizon or max(rtc.inference_delay + 8, 10), action_horizon)
    output.actions = blend_action_chunks(
        output.actions,
        rtc.prefix_actions,
        inference_delay=rtc.inference_delay,
        execution_horizon=horizon,
        schedule=rtc.prefix_schedule,
    )
    output.aux["rtc"] = {
        "mode": "blend",
        "inference_delay": rtc.inference_delay,
        "execution_horizon": horizon,
    }
