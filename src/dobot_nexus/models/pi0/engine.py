"""Pi0 timestep embeddings for whole-sampler graph replay."""

import sys

import torch

from dobot_nexus.modules.serving.sampler_engine import TorchSamplerEngine


class TorchPi0Engine(TorchSamplerEngine):
    MODEL_NAME = "Pi0"

    def _prepare_step_cache(self, static_inputs, num_steps, *, has_rtc_mask, rtc_clean_time):
        if "rtc_guided_target" in static_inputs[2]:
            return None
        if getattr(self.core, "pi05", False) or not hasattr(self.core, "action_in_proj"):
            return None
        posemb_sincos = sys.modules[type(self.core).__module__].posemb_sincos
        noise = static_inputs[1]
        batch, horizon = noise.shape[0], int(self.core.action_horizon)
        width = self.core.action_in_proj.out_features
        shape = (batch, horizon) if has_rtc_mask else (batch,)

        def tokens(time):
            t = torch.full(shape, time, device=noise.device, dtype=torch.float32)
            return posemb_sincos(t.to(self.core.embed_dtype), width)

        steps = []
        dt, time = -1.0 / num_steps, 1.0
        while time >= -dt / 2:
            step = tokens(time)
            if not has_rtc_mask:
                step = step.unsqueeze(1).expand(batch, horizon, width).contiguous()
            steps.append(step)
            time += dt
        return (tuple(steps), tokens(float(rtc_clean_time))) if has_rtc_mask else tuple(steps)

    def _wrap_suffix_with_cache(self, suffix_fn, step_cache, rtc_mask):
        if rtc_mask is not None:
            steps, clean = step_cache
            mask = rtc_mask[:, :, None]
            step_cache = (torch.where(mask, clean, step) for step in steps)
        steps = iter(step_cache)

        def suffix(*args, **kwargs):
            return suffix_fn(*args, cached_time_tokens=next(steps), **kwargs)

        return suffix
