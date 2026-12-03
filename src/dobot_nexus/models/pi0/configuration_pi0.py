from __future__ import annotations

from dataclasses import dataclass, field

import torch

from dobot_nexus.core.config import resolve_autocast, resolve_training_runtime
from dobot_nexus.modules.rtc import TrainRTCConfig

_DEFAULT_CAMERAS = {
    "base": "base_0_rgb",
    "left_wrist": "left_wrist_0_rgb",
    "right_wrist": "right_wrist_0_rgb",
}
_CAMERA_ALIASES = {
    "main_images": "base_0_rgb",
    "wrist_images": "left_wrist_0_rgb",
    "extra_view_images": "right_wrist_0_rgb",
}


def _positive_token_limit(value):
    if type(value) is not int or value <= 0:
        raise ValueError("model.max_token_len must be a positive integer.")
    return value


def restore_token_limit(model, saved_model, metadata):
    """Restore the tokenizer boundary, including the original 48-token BC default."""
    configured = saved_model.get("max_token_len", Pi0Config.max_token_len)
    trained = _positive_token_limit(metadata.get("max_token_len", configured))
    # Original Pi0 BC recorded its fixed 48-token limit even when the config requested another.
    legacy_bc = (
        metadata.get("target") == "dobot_nexus.models.pi0.modeling_pi0:Pi0Model"
        and trained == Pi0Config.max_token_len
    )
    if not legacy_bc and _positive_token_limit(configured) != trained:
        raise ValueError("Artifact max_token_len disagrees with its saved configuration.")
    if _positive_token_limit(model.get("max_token_len", trained)) != trained:
        raise ValueError("Cannot override trained model.max_token_len.")
    model["max_token_len"] = trained


def _torch_dtype(value: str, *, field: str) -> torch.dtype:
    normalized = value.lower()
    if normalized in {"bf16", "bfloat16", "bf16-mixed"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "16", "16-mixed"}:
        return torch.float16
    if normalized in {"fp32", "float32", "32", "32-true"}:
        return torch.float32
    raise ValueError(f"Unsupported Pi0 {field} {value!r}.")


@dataclass(frozen=True)
class Pi0Config:
    """Public Pi0 settings plus model-owned operator constants."""

    checkpoint: str
    precision: str
    parameter_precision: str
    state_dim: int
    action_dim: int
    action_horizon: int
    num_steps: int
    camera_mapping: dict[str, str]
    image_size: tuple[int, int]
    torch_compile: bool = False
    model_action_dim: int = 32
    max_token_len: int = 48
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    discrete_state_input: bool = False
    autocast: str = "auto"
    rtc: TrainRTCConfig = field(default_factory=TrainRTCConfig)

    torch_compile_mode: str = "max-autotune-no-cudagraphs"
    torch_compile_preserve_precision: bool = True
    cuda_graph: bool = False
    cuda_graph_max_entries: int = 2

    @classmethod
    def from_config(cls, config, *, mode: str) -> Pi0Config:
        if mode not in {"train", "infer"}:
            raise ValueError(f"Pi0 mode must be 'train' or 'infer', got {mode!r}.")
        model = config.model
        checkpoint = str(model.get("checkpoint") or "")
        if not checkpoint:
            raise ValueError(f"model.checkpoint is required when building Pi0 in {mode!r} mode.")

        configured_cameras = dict(model.get("io", {}).get("cameras", _DEFAULT_CAMERAS))
        camera_mapping = {
            str(public): _CAMERA_ALIASES.get(str(target), str(target))
            for public, target in configured_cameras.items()
        }
        image_size = tuple(int(item) for item in model.get("image_size", [224, 224]))
        if len(image_size) != 2:
            raise ValueError(f"Pi0 model.image_size must contain two values, got {image_size}.")
        legacy_backend = model.get("backend", {})
        runtime = config.get("runtime", {})
        compute_precision = str(
            model.get("precision", runtime.get("precision", "bf16"))
        )
        parameter_precision = str(
            model.get("parameter_precision", "fp32")
            if mode == "train"
            else model.get("inference_parameter_precision", compute_precision)
        )
        rtc_cfg = TrainRTCConfig.from_mapping(model.get("rtc"))
        result = cls(
            checkpoint=checkpoint,
            max_token_len=model.get("max_token_len", cls.max_token_len),
            precision=compute_precision,
            parameter_precision=parameter_precision,
            autocast=resolve_autocast(config),
            state_dim=int(model.state_dim),
            action_dim=int(model.action_dim),
            action_horizon=int(model.action_horizon),
            num_steps=int(
                config.get("inference", {}).get(
                    "num_steps", legacy_backend.get("num_inference_steps", 10)
                )
            ),
            camera_mapping=camera_mapping,
            image_size=(image_size[0], image_size[1]),
            torch_compile=bool(runtime.get("compile", False)),
            torch_compile_mode=runtime.get("compile_mode", cls.torch_compile_mode),
            torch_compile_preserve_precision=bool(runtime.get("compile_preserve_precision", True)),
            cuda_graph=bool(runtime.get("cuda_graph", False)),
            cuda_graph_max_entries=int(runtime.get("cuda_graph_max_entries", 2)),
            rtc=rtc_cfg,
        )
        result.validate()
        if (mode == "infer" and result.torch_dtype == torch.float32
                and result.parameter_torch_dtype != torch.float32):
            raise ValueError(
                "Pi0 FP32 inference compute requires model.inference_parameter_precision='fp32' "
                "(or omit it to follow model.precision)."
            )
        if mode == "train":
            if result.parameter_torch_dtype != torch.float32:
                raise ValueError(
                    "The aligned Pi0 operator requires model.parameter_precision='fp32' "
                    "during training."
                )
            runtime_precision = str(runtime.get("precision", compute_precision))
            runtime_dtype = _torch_dtype(runtime_precision, field="runtime precision")
            if runtime_dtype != result.torch_dtype:
                raise ValueError(
                    "Pi0 model.precision and runtime.precision must select the same compute "
                    f"dtype during training, got {compute_precision!r} and {runtime_precision!r}."
                )
            fsdp = config.get("runtime", {}).get("fsdp", {})
            enabled = fsdp.get("enabled", False)
            if enabled == "auto":
                enabled = resolve_training_runtime(config).fsdp.enabled
            if enabled is True:
                param_precision = str(fsdp.get("param_dtype", "bf16"))
                param_dtype = _torch_dtype(param_precision, field="runtime.fsdp.param_dtype")
                if param_dtype != result.torch_dtype:
                    raise ValueError(
                        "runtime.fsdp.param_dtype and model.precision must match during training, "
                        f"got {param_precision!r} and {compute_precision!r}."
                    )
        return result

    @property
    def inference_autocast_enabled(self) -> bool:
        return (self.autocast == "auto" and self.parameter_torch_dtype != self.torch_dtype
                and self.torch_dtype != torch.float32)

    @property
    def camera_names(self) -> tuple[str, ...]:
        return tuple(self.camera_mapping)

    @property
    def torch_dtype(self) -> torch.dtype:
        return _torch_dtype(self.precision, field="compute precision")

    @property
    def parameter_torch_dtype(self) -> torch.dtype:
        return _torch_dtype(self.parameter_precision, field="parameter precision")

    @property
    def core_dtype(self) -> str:
        return {
            torch.bfloat16: "bfloat16",
            torch.float16: "float16",
            torch.float32: "float32",
        }[self.torch_dtype]

    def core_kwargs(self) -> dict[str, object]:
        return {
            "pi05": False,
            "action_dim": self.model_action_dim,
            "action_horizon": self.action_horizon,
            "max_token_len": self.max_token_len,
            "paligemma_variant": self.paligemma_variant,
            "action_expert_variant": self.action_expert_variant,
            "dtype": self.core_dtype,
            "discrete_state_input": self.discrete_state_input,
            "pcd": False,
        }

    def validate(self) -> None:
        if self.cuda_graph_max_entries <= 0:
            raise ValueError("Pi0 cuda_graph_max_entries must be positive.")
        if self.torch_compile_mode not in {"default", "max-autotune-no-cudagraphs"}:
            raise ValueError("Pi0 compile_mode must disable compiler-owned CUDA Graphs.")
        _ = self.torch_dtype
        _ = self.parameter_torch_dtype
        _positive_token_limit(self.max_token_len)
        if self.state_dim <= 0 or self.action_dim <= 0 or self.action_horizon <= 0:
            raise ValueError("Pi0 state/action dimensions and horizon must be positive.")
        self.rtc.validate_horizon(self.action_horizon)
        if self.model_action_dim < max(self.state_dim, self.action_dim):
            raise ValueError("Pi0 public dimensions cannot exceed the 32-D operator boundary.")
        if self.num_steps <= 0:
            raise ValueError("Pi0 num_steps must be positive.")
        if self.image_size != (224, 224):
            raise ValueError("The aligned Pi0 operator requires model.image_size=[224, 224].")
        if set(self.camera_mapping.values()) != set(_DEFAULT_CAMERAS.values()):
            raise ValueError(
                "Pi0 cameras must populate base_0_rgb, left_wrist_0_rgb, and "
                "right_wrist_0_rgb exactly once."
            )
