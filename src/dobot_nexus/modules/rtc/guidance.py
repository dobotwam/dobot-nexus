"""Model-agnostic Real-Time Chunking guidance, prefix conditioning, and chunk blending."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch

from .configuration import PREFIX_SCHEDULES


def get_prefix_weights(
    inference_delay: int,
    execution_horizon: int,
    action_horizon: int,
    *,
    schedule: str = "exp",
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct soft-mask prefix weights W_i in [0, 1] across [0, action_horizon).

    - Steps [0, start): weight = 1.0 (committed inference delay region)
    - Steps [start, end): smooth decay from 1.0 -> 0.0 according to ``schedule``
    - Steps [end, action_horizon): weight = 0.0 (freshly generated postfix)
    """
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
    if end == 0:
        return torch.zeros(action_horizon, device=device, dtype=dtype)

    if normalized_schedule == "zeros":
        weights = torch.zeros(action_horizon, device=device, dtype=torch.float32)
        if start > 0:
            weights[:start] = 1.0
        return weights.to(dtype=dtype)

    if normalized_schedule == "ones":
        weights = torch.zeros(action_horizon, device=device, dtype=torch.float32)
        weights[:end] = 1.0
        return weights.to(dtype=dtype)

    transition_len = end - start
    parts: list[torch.Tensor] = []
    if start > 0:
        parts.append(torch.ones(start, device=device, dtype=torch.float32))
    if transition_len > 0:
        lin = torch.linspace(
            1.0, 0.0, transition_len + 2, device=device, dtype=torch.float32
        )[1:-1]
        if normalized_schedule == "exp":
            lin = lin * torch.expm1(lin) / (math.e - 1.0)
        parts.append(lin)
    trailing = action_horizon - end
    if trailing > 0:
        parts.append(torch.zeros(trailing, device=device, dtype=torch.float32))
    return torch.cat(parts, dim=0).to(dtype=dtype)


def compute_guidance_weight(
    time: float | torch.Tensor,
    *,
    max_guidance_weight: float = 10.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute PiGDM flow-matching guidance scale beta(t) for t in [0, 1] (t=1 noise, t=0 clean)."""
    if max_guidance_weight <= 0.0 or not math.isfinite(max_guidance_weight):
        raise ValueError(
            f"max_guidance_weight must be finite and positive, got {max_guidance_weight}."
        )
    t = torch.as_tensor(time, device=device, dtype=torch.float32)
    tau = 1.0 - t
    cap = torch.tensor(float(max_guidance_weight), device=t.device, dtype=torch.float32)

    safe_tau = tau.clamp(min=1e-6, max=1.0 - 1e-6)
    one_minus_tau = 1.0 - safe_tau
    one_minus_tau_sq = one_minus_tau.square()
    inv_r2 = (one_minus_tau_sq + safe_tau.square()) / one_minus_tau_sq
    raw_weight = (one_minus_tau / safe_tau) * inv_r2
    clipped = torch.minimum(raw_weight, cap)
    weight = torch.where((tau <= 1e-6) | (tau >= 1.0 - 1e-6), cap, clipped)
    return weight.to(dtype=dtype)


def pad_prefix_tensor(
    prefix_actions: torch.Tensor,
    *,
    batch_size: int,
    action_horizon: int,
    action_dim: int,
) -> tuple[torch.Tensor, int, int]:
    """Broadcast/pad prefix [B|1, L, D_p] to [B, H, D]; return (padded, eff_len, eff_dim)."""
    if prefix_actions.ndim == 2:
        prefix_actions = prefix_actions.unsqueeze(0)
    if prefix_actions.ndim != 3:
        raise ValueError(
            f"prefix_actions must be 2D or 3D, got shape {tuple(prefix_actions.shape)}."
        )
    if prefix_actions.shape[0] == 1 and batch_size > 1:
        prefix_actions = prefix_actions.expand(batch_size, -1, -1)
    if prefix_actions.shape[0] != batch_size:
        raise ValueError(
            f"prefix_actions batch {prefix_actions.shape[0]} != observation batch {batch_size}."
        )
    eff_len = min(int(prefix_actions.shape[1]), int(action_horizon))
    eff_dim = min(int(prefix_actions.shape[2]), int(action_dim))
    padded = torch.zeros(
        (batch_size, action_horizon, action_dim),
        device=prefix_actions.device,
        dtype=prefix_actions.dtype,
    )
    if eff_len > 0 and eff_dim > 0:
        padded[:, :eff_len, :eff_dim] = prefix_actions[:, :eff_len, :eff_dim]
    return padded, eff_len, eff_dim


def pin_prefix_actions(
    x_t: torch.Tensor,
    prefix_actions: torch.Tensor,
    inference_delay: int,
) -> tuple[torch.Tensor, int]:
    """Pin the committed prefix slice [:, :eff_delay, :] for Training-Time Prefix RTC."""
    batch_size, horizon, dim = x_t.shape
    padded, eff_len, _ = pad_prefix_tensor(
        prefix_actions.to(device=x_t.device, dtype=x_t.dtype),
        batch_size=batch_size,
        action_horizon=horizon,
        action_dim=dim,
    )
    eff_delay = min(max(int(inference_delay), 0), eff_len)
    if eff_delay <= 0:
        return x_t, 0
    return torch.cat([padded[:, :eff_delay, :], x_t[:, eff_delay:, :]], dim=1), eff_delay


def build_prefix_timesteps(
    batch_size: int,
    action_horizon: int,
    *,
    time: float | torch.Tensor,
    inference_delay: int,
    device: torch.device | str,
    clean_time: float = 0.0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build tokenwise timesteps [B, H] with clean_time on [:delay] and time on [delay:]."""
    eff_delay = min(max(int(inference_delay), 0), int(action_horizon))
    timesteps = torch.full((batch_size, action_horizon), float(time), device=device, dtype=dtype)
    if eff_delay > 0:
        timesteps[:, :eff_delay] = float(clean_time)
    return timesteps


def guided_denoise_step(
    x_t: torch.Tensor,
    *,
    time: float | torch.Tensor,
    prefix_actions: torch.Tensor | None,
    inference_delay: int,
    execution_horizon: int,
    denoiser_fn: Callable[[torch.Tensor], torch.Tensor],
    valid_action_dim: int | None = None,
    schedule: str = "exp",
    max_guidance_weight: float = 10.0,
) -> torch.Tensor:
    """Apply one PiGDM soft-mask pseudoinverse-guided velocity step via VJP wrt x_t."""
    if prefix_actions is None or prefix_actions.numel() == 0:
        return denoiser_fn(x_t)

    # Exit any outer torch.inference_mode() so x_in and intermediate suffix activations
    # can build a local autograd graph for the VJP wrt x_t.
    with torch.inference_mode(False):
        x_base = x_t.detach().clone()
        prefix_clean = (
            prefix_actions.detach().clone()
            if prefix_actions.is_inference()
            else prefix_actions.detach()
        )
        batch_size, horizon, total_dim = x_base.shape
        target, eff_len, eff_dim = pad_prefix_tensor(
            prefix_clean.to(device=x_base.device, dtype=torch.float32),
            batch_size=batch_size,
            action_horizon=horizon,
            action_dim=total_dim,
        )
        if valid_action_dim is not None:
            eff_dim = min(eff_dim, int(valid_action_dim))
        eff_horizon = min(int(execution_horizon), eff_len)
        if eff_horizon <= 0 or eff_dim <= 0:
            return denoiser_fn(x_base)
        eff_delay = min(max(int(inference_delay), 0), eff_horizon)

        step_weights = get_prefix_weights(
            eff_delay,
            eff_horizon,
            horizon,
            schedule=schedule,
            device=x_base.device,
            dtype=torch.float32,
        )[None, :, None]
        dim_mask = torch.zeros((1, 1, total_dim), device=x_base.device, dtype=torch.float32)
        dim_mask[:, :, :eff_dim] = 1.0
        weights = step_weights * dim_mask

        with torch.enable_grad():
            x_in = x_base.requires_grad_(True)
            v_t = denoiser_fn(x_in)
            t_f32 = torch.as_tensor(time, device=x_base.device, dtype=torch.float32)
            if t_f32.is_inference():
                t_f32 = t_f32.clone()
            while t_f32.ndim < x_in.ndim:
                t_f32 = t_f32.unsqueeze(-1)
            x0_hat = x_in.float() - t_f32 * v_t.float()
            err = (target - x0_hat) * weights
            correction = torch.autograd.grad(
                outputs=x0_hat,
                inputs=x_in,
                grad_outputs=err.detach(),
                retain_graph=False,
            )[0]

        beta = compute_guidance_weight(
            time.clone() if isinstance(time, torch.Tensor) and time.is_inference() else time,
            max_guidance_weight=max_guidance_weight,
            device=x_base.device,
            dtype=torch.float32,
        )
        while beta.ndim < v_t.ndim:
            beta = beta.unsqueeze(-1)
        guided_v = (v_t.float() - beta * correction.float()).to(dtype=v_t.dtype)
        return guided_v.detach()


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
    weights = (
        get_prefix_weights(
            eff_delay,
            eff_horizon,
            horizon,
            schedule=schedule,
            device="cpu",
            dtype=torch.float32,
        )
        .numpy()[:, None]
    )
    result = actions.copy()
    w_slice = weights[None, :eff_horizon, :]
    result[:, :eff_horizon, :] = (
        w_slice * prefix[:, :eff_horizon, :] + (1.0 - w_slice) * result[:, :eff_horizon, :]
    )
    return np.ascontiguousarray(result, dtype=np.float32)
