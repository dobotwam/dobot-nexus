"""Native timestep projections shared by inference numerical profiles."""

import torch


def prepare_modulations(
    core,
    observation,
    noise,
    num_steps,
    *,
    inference_delay: int = 0,
    rtc_clean_time: float = 0.0,
):
    """Cache native condition projections for one immutable inference graph.

    Use the sampler's repeated FP64 Python time additions and FP32 tensor
    construction exactly. Batching all timesteps into one GEMM could change
    accumulation order, so each step keeps the original inference batch size.
    """
    if core.llm.adarms != [False, True]:
        raise ValueError("Modulation caching requires the Pi0.5 action expert.")
    norms = [
        norm
        for layer in core.llm.layers
        for norm in (layer.pre_attention_norms[-1], layer.pre_ffw_norms[-1])
    ]
    norms.append(core.llm.final_norms[-1])
    horizon = int(getattr(core, "action_horizon", noise.shape[1]))
    eff_delay = min(max(int(inference_delay), 0), horizon)
    outputs = []
    dt, time = -1.0 / num_steps, 1.0
    while time >= -dt / 2:
        if eff_delay > 0:
            timestep = torch.full(
                (noise.shape[0], horizon),
                time,
                device=noise.device,
                dtype=torch.float32,
            )
            timestep[:, :eff_delay] = float(rtc_clean_time)
        else:
            timestep = torch.full(
                (noise.shape[0],), time, device=noise.device, dtype=torch.float32
            )
        # Reuse embed_suffix so input casts, sin/cos and both time MLPs retain
        # their original operator ordering. The action tokens are discarded.
        _, _, _, condition = core.embed_suffix(observation, noise, timestep)
        outputs.append(
            tuple(
                norm.ada_modulation(
                    condition.to(norm.ada_modulation.weight.dtype),
                )
                for norm in norms
            )
        )
        time += dt
    return tuple(outputs)


def prepare_rtc_modulations(
    core,
    observation,
    noise,
    num_steps,
    *,
    rtc_clean_time: float = 0.0,
):
    """Cache [B, H, 3*width] step and clean AdaRMS projections for dynamic-delay RTC replay.

    Uses [B, H] 2D timesteps so cuBLAS dispatches the exact same GEMM kernels as eager
    tokenwise ``embed_suffix``, preserving bit-exact BF16 parity across arbitrary delays.
    """
    if core.llm.adarms != [False, True]:
        raise ValueError("Modulation caching requires the Pi0.5 action expert.")
    norms = [
        norm
        for layer in core.llm.layers
        for norm in (layer.pre_attention_norms[-1], layer.pre_ffw_norms[-1])
    ]
    norms.append(core.llm.final_norms[-1])
    horizon = int(getattr(core, "action_horizon", noise.shape[1]))
    step_outputs = []
    dt, time = -1.0 / num_steps, 1.0
    while time >= -dt / 2:
        timestep = torch.full(
            (noise.shape[0], horizon), time, device=noise.device, dtype=torch.float32
        )
        _, _, _, condition = core.embed_suffix(observation, noise, timestep)
        step_outputs.append(
            tuple(
                norm.ada_modulation(condition.to(norm.ada_modulation.weight.dtype))
                for norm in norms
            )
        )
        time += dt

    clean_timestep = torch.full(
        (noise.shape[0], horizon), float(rtc_clean_time), device=noise.device, dtype=torch.float32
    )
    _, _, _, clean_cond = core.embed_suffix(observation, noise, clean_timestep)
    clean_outputs = tuple(
        norm.ada_modulation(clean_cond.to(norm.ada_modulation.weight.dtype))
        for norm in norms
    )
    return tuple(step_outputs), clean_outputs
