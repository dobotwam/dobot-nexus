"""Model-agnostic Real-Time Chunking (RTC) primitives for VLA training and inference.

Torch-backed operators in ``guidance`` and ``training`` are loaded lazily so
importing ``dobot_nexus.inference`` or transport utilities never imports Torch.
"""

from __future__ import annotations

from typing import Any

from .blending import blend_action_chunks, numpy_prefix_weights
from .configuration import (
    DELAY_DISTRIBUTIONS,
    INFER_RTC_MODES,
    PREFIX_SCHEDULES,
    InferRTCConfig,
    TrainRTCConfig,
    restore_artifact_rtc_config,
)
from .latency import LatencyTracker
from .queue import ActionChunkQueue, slice_valid_action_prefix

_GUIDANCE_EXPORTS = frozenset(
    {
        "build_prefix_timesteps",
        "compute_guidance_weight",
        "get_prefix_weights",
        "guided_denoise_step",
        "pad_prefix_tensor",
        "pin_prefix_actions",
    }
)
_TRAINING_EXPORTS = frozenset(
    {
        "RTCFlowBatch",
        "masked_rtc_loss",
        "prepare_rtc_flow_targets",
        "reduce_masked_rtc_partitions",
        "rtc_training_metrics",
        "sample_inference_delays",
    }
)

__all__ = [
    "ActionChunkQueue",
    "DELAY_DISTRIBUTIONS",
    "INFER_RTC_MODES",
    "InferRTCConfig",
    "LatencyTracker",
    "PREFIX_SCHEDULES",
    "RTCFlowBatch",
    "TrainRTCConfig",
    "blend_action_chunks",
    "build_prefix_timesteps",
    "compute_guidance_weight",
    "get_prefix_weights",
    "guided_denoise_step",
    "masked_rtc_loss",
    "numpy_prefix_weights",
    "pad_prefix_tensor",
    "pin_prefix_actions",
    "prepare_rtc_flow_targets",
    "reduce_masked_rtc_partitions",
    "restore_artifact_rtc_config",
    "rtc_training_metrics",
    "sample_inference_delays",
    "slice_valid_action_prefix",
]


def __getattr__(name: str) -> Any:
    if name in _GUIDANCE_EXPORTS:
        from . import guidance

        return getattr(guidance, name)
    if name in _TRAINING_EXPORTS:
        from . import training

        return getattr(training, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
