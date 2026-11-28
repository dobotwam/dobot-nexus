"""Model-agnostic Training-Time Action Conditioning (TTAC / Training-Time RTC) primitives."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .configuration import TrainRTCConfig


@dataclass(frozen=True)
class RTCFlowBatch:
    """Tokenwise flow-matching inputs and postfix supervision mask for RTC training."""

    x_t: torch.Tensor
    u_t: torch.Tensor
    timestep: torch.Tensor
    delays: torch.Tensor
    loss_mask: torch.Tensor


def sample_inference_delays(
    batch_size: int,
    action_horizon: int,
    config: TrainRTCConfig,
    *,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Sample integer inference delays d_b in [0, max_delay] for a training batch."""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.")
    config.validate_horizon(action_horizon)
    target_device = torch.device(device)

    if not config.enabled or config.max_delay == 0:
        return torch.zeros(batch_size, dtype=torch.long, device=target_device)

    max_d = config.max_delay
    if config.delay_distribution == "constant":
        delays = torch.full((batch_size,), max_d, dtype=torch.long, device=target_device)
    elif config.delay_distribution == "uniform":
        delays = torch.randint(
            0, max_d + 1, (batch_size,), device=target_device, dtype=torch.long, generator=generator
        )
    elif config.delay_distribution == "exp":
        support = torch.arange(0, max_d + 1, device=target_device, dtype=torch.float32)
        probs = torch.exp(-config.exp_decay * support)
        probs = probs / probs.sum()
        # Inverse-CDF sampling keeps device-local Generator determinism on both CPU and CUDA.
        cdf = torch.cumsum(probs, dim=0)
        cdf[-1] = 1.0
        u = torch.rand(batch_size, device=target_device, dtype=torch.float32, generator=generator)
        delays = torch.searchsorted(cdf, u, right=False).clamp_(0, max_d).long()
    else:
        raise ValueError(f"Unsupported delay_distribution: {config.delay_distribution!r}.")

    if config.zero_delay_prob > 0.0:
        zero_draw = torch.rand(
            batch_size, device=target_device, dtype=torch.float32, generator=generator
        )
        delays = torch.where(zero_draw < config.zero_delay_prob, torch.zeros_like(delays), delays)

    return delays


def prepare_rtc_flow_targets(
    actions: torch.Tensor,
    noise: torch.Tensor,
    time: torch.Tensor,
    delays: torch.Tensor,
    *,
    clean_time: float = 0.0,
) -> RTCFlowBatch:
    """Construct prefix-conditioned noisy actions, tokenwise timesteps, and postfix loss mask.

    Under the Nexus/OpenPI flow convention (t=1 is Gaussian noise, t=0 is clean action):
    - Prefix steps (0 <= i < d_b) receive clean actions and timestep = clean_time (0.0).
    - Postfix steps (d_b <= i < H) receive t_b * noise + (1 - t_b) * actions and timestep = t_b.
    """
    if actions.ndim != 3:
        raise ValueError(f"actions must have shape [B,H,D], got {tuple(actions.shape)}.")
    if noise.shape != actions.shape:
        raise ValueError(
            f"noise shape {tuple(noise.shape)} must match actions shape {tuple(actions.shape)}."
        )
    batch_size, horizon, _ = actions.shape
    if delays.shape != (batch_size,):
        raise ValueError(
            f"delays must have shape ({batch_size},), got {tuple(delays.shape)}."
        )
    delays_long = delays.to(device=actions.device, dtype=torch.long)
    if bool((delays_long < 0).any() or (delays_long >= horizon).any()):
        raise ValueError(f"All delays must lie in [0, {horizon - 1}].")

    if time.ndim == 1:
        if time.shape[0] != batch_size:
            raise ValueError(f"time batch {time.shape[0]} does not match {batch_size}.")
        base_time = time[:, None].expand(batch_size, horizon)
    elif time.ndim == 2:
        if time.shape != (batch_size, horizon):
            raise ValueError(
                f"2D time must have shape ({batch_size}, {horizon}), got {tuple(time.shape)}."
            )
        base_time = time
    else:
        raise ValueError(f"time must be 1D [B] or 2D [B,H], got {tuple(time.shape)}.")

    step_indices = torch.arange(horizon, device=actions.device, dtype=torch.long)[None, :]
    is_prefix = step_indices < delays_long[:, None]
    loss_mask = ~is_prefix

    time_expanded = base_time.unsqueeze(-1).to(dtype=actions.dtype)
    x_t_noisy = time_expanded * noise + (1.0 - time_expanded) * actions
    x_t = torch.where(is_prefix.unsqueeze(-1), actions, x_t_noisy)
    u_t = noise - actions

    clean_fill = torch.full_like(base_time, float(clean_time))
    token_timestep = torch.where(is_prefix, clean_fill, base_time)

    return RTCFlowBatch(
        x_t=x_t,
        u_t=u_t,
        timestep=token_timestep,
        delays=delays_long,
        loss_mask=loss_mask,
    )


def masked_rtc_loss(
    loss_per_step: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    sync_distributed: bool = False,
) -> torch.Tensor:
    """Average per-timestep flow MSE strictly over postfix tokens (i >= d_b).

    Accumulates numerator and valid-token count in FP32 so FP16/BF16 per-step losses
    cannot overflow before normalization. When ``sync_distributed=True`` under an
    initialized distributed process group, normalizes by the global valid-token count
    divided by ``world_size`` so DDP/FSDP gradient averaging matches unpartitioned
    effective-batch normalization.
    """
    if loss_per_step.ndim != 2:
        raise ValueError(
            f"loss_per_step must have shape [B,H], got {tuple(loss_per_step.shape)}."
        )
    if loss_mask.shape != loss_per_step.shape or loss_mask.dtype != torch.bool:
        raise ValueError(
            f"loss_mask must be bool{tuple(loss_per_step.shape)}, got "
            f"{loss_mask.dtype}{tuple(loss_mask.shape)}."
        )
    mask_f32 = loss_mask.to(dtype=torch.float32)
    valid_count = mask_f32.sum()
    if float(valid_count.detach().cpu()) <= 0.0:
        raise ValueError("masked_rtc_loss requires at least one unmasked postfix action step.")
    loss_sum = (loss_per_step.float() * mask_f32).sum()
    denom = valid_count
    if (
        sync_distributed
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    ):
        global_valid = valid_count.detach().clone()
        torch.distributed.all_reduce(global_valid, op=torch.distributed.ReduceOp.SUM)
        denom = global_valid / float(torch.distributed.get_world_size())
    return loss_sum / denom


def reduce_masked_rtc_partitions(
    partitions: (
        list[tuple[torch.Tensor, torch.Tensor]]
        | tuple[tuple[torch.Tensor, torch.Tensor], ...]
    ),
) -> torch.Tensor:
    """Reduce multiple (loss_per_step, loss_mask) microbatches/shards by total valid tokens."""
    if not partitions:
        raise ValueError("reduce_masked_rtc_partitions requires at least one partition.")
    total_sum: torch.Tensor | None = None
    total_valid: torch.Tensor | None = None
    for loss_per_step, loss_mask in partitions:
        if loss_per_step.ndim != 2:
            raise ValueError(
                f"loss_per_step must have shape [B,H], got {tuple(loss_per_step.shape)}."
            )
        if loss_mask.shape != loss_per_step.shape or loss_mask.dtype != torch.bool:
            raise ValueError(
                f"loss_mask must be bool{tuple(loss_per_step.shape)}, got "
                f"{loss_mask.dtype}{tuple(loss_mask.shape)}."
            )
        mask_f32 = loss_mask.to(dtype=torch.float32)
        part_sum = (loss_per_step.float() * mask_f32).sum()
        part_valid = mask_f32.sum()
        total_sum = part_sum if total_sum is None else (total_sum + part_sum)
        total_valid = part_valid if total_valid is None else (total_valid + part_valid)
    assert total_sum is not None and total_valid is not None
    if float(total_valid.detach().cpu()) <= 0.0:
        raise ValueError(
            "reduce_masked_rtc_partitions requires at least one unmasked postfix action step."
        )
    return total_sum / total_valid


def rtc_training_metrics(
    delays: torch.Tensor,
    loss_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Build detached scalar metrics summarizing RTC training batch conditioning."""
    delays_f = delays.detach().float()
    return {
        "rtc_delay_mean": delays_f.mean(),
        "rtc_delay_max": delays_f.max(),
        "rtc_postfix_fraction": loss_mask.detach().float().mean(),
    }
