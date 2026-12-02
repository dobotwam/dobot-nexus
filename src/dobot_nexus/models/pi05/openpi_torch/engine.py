"""Pi0.5 region compilation and timestep modulation caching."""

import functools

import torch

from dobot_nexus.modules.serving.sampler_engine import (
    TorchSamplerEngine,
    _autocast_signature,
    _CapturedSampler,
    _map_tensors,
    _signature,
    _tensor_leaves,
)

__all__ = ["TorchPi05Engine", "_autocast_signature", "_CapturedSampler", "_map_tensors",
           "_signature", "_tensor_leaves"]


class TorchPi05Engine(TorchSamplerEngine):
    ALLOWED_COMPILE_MODES = ("legacy", "openpi", *TorchSamplerEngine.ALLOWED_COMPILE_MODES)
    MODEL_NAME = "Pi0.5"

    def __init__(self, core, *, compile=False, compile_mode="max-autotune-no-cudagraphs",
                 preserve_precision=True, **kwargs):
        if compile and compile_mode in {"legacy", "openpi"} and not preserve_precision:
            raise ValueError("Pi0.5 native compilation requires compile_preserve_precision=true.")
        super().__init__(core, compile=compile, compile_mode=compile_mode,
                         preserve_precision=preserve_precision, **kwargs)

    def _legacy_ops(self):
        if (not getattr(self.core, "pi05", False)
                or getattr(self.core, "preserve_projection_inputs", False)
                or any(getattr(module, "openpi_math", False)
                       or getattr(module, "memory_modulation", None) is not None
                       for module in self.core.modules())):
            raise ValueError(
                "Pi0.5 legacy compilation requires the baseline legacy "
                "operator profile without memory modules."
            )
        if not hasattr(torch.library, "custom_op"):
            raise RuntimeError(
                "Pi0.5 legacy compilation requires torch.library.custom_op; "
                "install a recent PyTorch release (validated with 2.10)."
            )
        from . import legacy_ops

        return legacy_ops

    def _openpi_ops(self):
        if (not getattr(self.core, "pi05", False)
                or not getattr(self.core, "preserve_projection_inputs", False)):
            raise ValueError("Pi0.5 openpi compilation requires the OpenPI numerical profile.")
        if not hasattr(torch.library, "custom_op"):
            raise RuntimeError(
                "Pi0.5 openpi compilation requires torch.library.custom_op; "
                "install a recent PyTorch release (validated with 2.10)."
            )
        from . import openpi_ops

        return openpi_ops

    def _compile_regions(self, options):
        if self.compile_mode not in {"legacy", "openpi"}:
            return super()._compile_regions(options)
        ops = self._legacy_ops() if self.compile_mode == "legacy" else self._openpi_ops()
        prefix = functools.partial(self.core.build_prefix_cache, inference_ops=ops)
        suffix = functools.partial(self.core.run_suffix, inference_ops=ops)
        native_options = {**options, "max_autotune": False}
        return prefix, torch.compile(suffix, options=native_options, fullgraph=True, dynamic=False)

    def _prepare_step_cache(self, static_inputs, num_steps, *, has_rtc_mask, rtc_clean_time):
        if not getattr(self.core, "pi05", False):
            return None
        from .conditioning import prepare_modulations, prepare_rtc_modulations

        observation, noise, _ = static_inputs
        if has_rtc_mask:
            return prepare_rtc_modulations(self.core, observation, noise, num_steps,
                                           rtc_clean_time=rtc_clean_time)
        return prepare_modulations(self.core, observation, noise, num_steps)

    def _wrap_suffix_with_cache(self, suffix_fn, step_cache, rtc_mask):
        if rtc_mask is not None:
            steps, clean = step_cache
            mask = rtc_mask[:, :, None]
            step_cache = (tuple(torch.where(mask, c, s) for c, s in zip(clean, step, strict=True))
                          for step in steps)
        steps = iter(step_cache)

        def suffix(*args, **kwargs):
            return suffix_fn(*args, cached_modulations=next(steps), **kwargs)

        return suffix
