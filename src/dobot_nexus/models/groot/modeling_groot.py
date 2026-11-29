"""Nexus behavior cloning, deployment and inference hooks for native GR00T-N1.7."""

from __future__ import annotations

import json
import time
from dataclasses import fields
from itertools import chain
from pathlib import Path

import torch
from torch.nn import functional as F

from dobot_nexus.core.config import Config
from dobot_nexus.core.contracts import (
    ObservationBatch,
    PolicyOutput,
    PolicySpec,
    SamplingOptions,
    TrainOutput,
)
from dobot_nexus.data import save_norm_stats
from dobot_nexus.models.base import BaseVLAModule

from .configuration_groot import GrootConfig, _bool, validate_artifact_data_overrides
from .data_adapter_groot import GrootDataAdapter, move_inputs, move_model_kwargs
from .torch_core.configuration import Gr00tN1d7CoreConfig
from .torch_core.groot_n1d7 import Gr00tN1d7Core
from .training.checkpoint import load_groot_checkpoint, strip_prefixes


class GrootModel(BaseVLAModule):
    validate_artifact_data_overrides = staticmethod(validate_artifact_data_overrides)

    def __init__(self, config, *, mode: str, core_model=None, processor=None):
        super().__init__()
        self.root_config = config
        self.mode = mode
        cfg = self.groot_config = GrootConfig.from_config(config, mode=mode)
        self.core_config = Gr00tN1d7CoreConfig(
            **{f.name: getattr(cfg, f.name) for f in fields(Gr00tN1d7CoreConfig)}
        )
        self.loaded_checkpoint = None
        if core_model is None:
            if not cfg.checkpoint and not (cfg.init_from_backbone_only and cfg.backbone_path):
                raise ValueError(
                    "GR00T requires model.checkpoint or backbone-only training weights"
                )
            if mode == "infer" and cfg.artifact and cfg.backbone_config is None:
                raise FileNotFoundError("GR00T Artifact requires deployment/backbone_config.json")
            with torch.device("meta"):
                self.core_model = Gr00tN1d7Core(
                    self.core_config,
                    backbone_config=cfg.backbone_config,
                    backbone_path=cfg.backbone_path,
                    local_files_only=cfg.local_files_only,
                    attention_backend=cfg.attention_backend,
                )
                self._configure_core()
            self.loaded_checkpoint = self._load_core_checkpoint()
        else:
            self.core_model = core_model
            self._configure_core()
        if any(t.is_meta for t in chain(self.core_model.parameters(), self.core_model.buffers())):
            raise RuntimeError("GR00T core contains uninitialized meta tensors")
        self.core_model.to(dtype=cfg.parameter_torch_dtype)
        restore_rotary = getattr(
            getattr(self.core_model, "backbone", None), "restore_fp32_rotary_buffers", None
        )
        if restore_rotary is not None:
            restore_rotary()
        if mode == "train":
            tune_memory = _bool(
                config.get("model", {}).get("tune_memory", True), "model.tune_memory"
            )
            for name, flags in (
                ("backbone", (cfg.tune_llm, cfg.tune_visual, cfg.tune_top_llm_layers)),
                (
                    "action_head",
                    (cfg.tune_projector, cfg.tune_diffusion_model, cfg.tune_vlln, tune_memory),
                ),
            ):
                component = getattr(self.core_model, name, None)
                setter = getattr(component, "set_trainable_parameters", None)
                if setter is not None:
                    try:
                        setter(*flags)
                    except TypeError:
                        setter(*flags[:3])
                elif component is not None and not any(flags):
                    component.requires_grad_(False)
            if {p.dtype for p in self.parameters()} != {torch.float32}:
                raise RuntimeError("GR00T training requires FP32 master parameters")
            if not any(p.requires_grad for p in self.parameters()):
                raise ValueError("GR00T training requires at least one trainable parameter")
            if _bool(
                config.get("train", {}).get("gradient_checkpointing", False),
                "train.gradient_checkpointing",
            ):
                self.core_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
        self.adapter = self._build_adapter(processor=processor)
        if mode == "train":
            self._record_config(config)
        else:
            self.eval()

    @classmethod
    def from_config(cls, config, *, mode: str):
        return cls(config, mode=mode)

    def _configure_core(self) -> None:
        """Construction hook for model-owned extensions before checkpoint materialization."""

    def _load_core_checkpoint(self):
        cfg = self.groot_config
        return load_groot_checkpoint(
            self.core_model,
            cfg.checkpoint,
            backbone_path=cfg.backbone_path,
            init_from_backbone_only=cfg.init_from_backbone_only,
            mode=self.mode,
            select_layer=cfg.select_layer,
        )

    def _build_adapter(self, *, processor=None):
        return GrootDataAdapter(
            self.groot_config, self.root_config, processor=processor, mode=self.mode
        )

    def encode_features(self, vl_input, action_input, **kwargs):
        return self.core_model.encode_features(vl_input, action_input, **kwargs)

    def _record_config(self, config):
        model_cfg = config.setdefault("model", Config())
        data_cfg = config.setdefault("data", Config())
        for key in (
            "state_dim",
            "action_dim",
            "action_horizon",
            "max_state_dim",
            "max_action_dim",
            "embodiment_id",
            "embodiment_tag",
            "select_layer",
            "backbone_embedding_dim",
            "state_history_length",
            "formalize_language",
            "attention_backend",
        ):
            model_cfg[key] = getattr(self.groot_config, key)
        model_cfg["image_size"] = list(self.groot_config.image_size)
        model_cfg["camera_names"] = list(self.groot_config.camera_names)
        if not model_cfg.get("processor_path") and self.groot_config.processor_path:
            model_cfg["processor_path"] = self.groot_config.processor_path
        resolved_action = (
            self.root_config.get("data", {}).get("transforms", {}).get("action")
        )
        if resolved_action is not None:
            data_cfg.setdefault("transforms", Config())["action"] = Config(dict(resolved_action))
        data_cfg["mask_episode_padding"] = self.adapter.pipeline.mask_episode_padding
        data_cfg["normalization"] = self.adapter.pipeline.normalization
        if self.adapter.pipeline.norm_stats_path:
            data_cfg["norm_stats_path"] = str(self.adapter.pipeline.norm_stats_path)

    def build_train_dataloader(self, config):
        if self.mode != "train":
            raise RuntimeError("GR00T training dataloader requires train mode")
        loader = self.adapter.pipeline.build_dataloader()
        self._record_config(config)
        return loader

    def training_step(self, batch) -> TrainOutput:
        if self.mode != "train":
            raise RuntimeError("GR00T training_step requires train mode")
        parameter = next(self.core_model.parameters())
        device = parameter.device
        # FSDP2 materializes the compute parameters for the duration of this forward.
        # LocalRuntime keeps FP32 masters and handles AMP in its training context.
        vl = move_inputs(batch["vl_input"], device, parameter.dtype)
        inputs = move_inputs(batch["action_input"], device, parameter.dtype)
        extra = move_model_kwargs(batch.get("model_kwargs"), device, parameter.dtype)
        rng = (
            torch.cuda.default_generators[device.index]
            if device.type == "cuda"
            else torch.default_generator
        )
        loss = self.core_model.compute_loss(vl, inputs, rng=rng, **extra)["loss"]
        return TrainOutput(
            loss=loss, metrics={"bc_loss": loss.detach(), "flow_loss": loss.detach()}
        )

    @torch.inference_mode()
    def predict_action_chunk(
        self, observation: ObservationBatch, options: SamplingOptions
    ) -> PolicyOutput:
        if self.mode != "infer":
            raise RuntimeError("GR00T predict_action_chunk requires infer mode")
        started = time.perf_counter()
        cfg = self.groot_config
        param = next(self.core_model.parameters())
        encoded = self.adapter.move_encoded(
            self.adapter.encode_observation(observation), param.device, param.dtype
        )
        rng = (
            None
            if options.seed is None
            else torch.Generator(device=param.device).manual_seed(options.seed)
        )
        noise = options.noise
        if noise is not None:
            batch = len(encoded.raw_state)
            noise = torch.as_tensor(noise, device=param.device, dtype=param.dtype)
            if noise.ndim == 2:
                noise = noise.unsqueeze(0).expand(batch, -1, -1)
            if (
                noise.ndim != 3
                or noise.shape[:2] != (batch, cfg.action_horizon)
                or noise.shape[2] not in {cfg.max_action_dim, cfg.action_dim}
            ):
                raise ValueError(
                    f"Invalid GR00T noise shape {tuple(noise.shape)} for batch={batch}, "
                    f"horizon={cfg.action_horizon}, widths={cfg.action_dim}/{cfg.max_action_dim}"
                )
            noise = F.pad(noise, (0, cfg.max_action_dim - noise.shape[-1]))
        steps = cfg.num_steps if options.num_steps is None else options.num_steps
        if type(steps) is not int or steps <= 0:
            raise ValueError(f"SamplingOptions.num_steps must be positive, got {steps!r}")
        model_start = time.perf_counter()
        with torch.autocast(
            device_type=param.device.type,
            dtype=cfg.torch_dtype,
            enabled=cfg.autocast == "auto"
            and cfg.torch_dtype != torch.float32
            and cfg.torch_dtype != param.dtype,
        ):
            pred = self.core_model.sample_actions(
                encoded.vl_input,
                encoded.action_input,
                num_steps=steps,
                noise=noise,
                rng=rng,
                **encoded.model_kwargs,
            )
        actions = pred["action_pred"].to(device="cpu", dtype=torch.float32).numpy()
        model_ms = (time.perf_counter() - model_start) * 1000
        output = self.adapter.decode_actions(actions, aux={"raw_state": encoded.raw_state})
        output.timing.update(model_ms=model_ms, total_ms=(time.perf_counter() - started) * 1000)
        return output

    @property
    def policy_spec(self) -> PolicySpec:
        cfg = self.groot_config
        return PolicySpec(
            model_name="groot",
            implementation="groot-n1d7-pytorch",
            camera_names=cfg.camera_names,
            state_dim=cfg.state_dim,
            action_dim=cfg.action_dim,
            action_horizon=cfg.action_horizon,
            image_size=cfg.image_size,
        )

    def artifact_metadata(self) -> dict:
        cfg = self.groot_config
        return {
            **super().artifact_metadata(),
            "max_state_dim": cfg.max_state_dim,
            "max_action_dim": cfg.max_action_dim,
            "embodiment_tag": cfg.embodiment_tag,
            "embodiment_id": cfg.embodiment_id,
            "select_layer": cfg.select_layer,
            "backbone_embedding_dim": cfg.backbone_embedding_dim,
            "compute_precision": cfg.precision,
            "parameter_precision": cfg.parameter_precision,
            "normalization": self.adapter.pipeline.normalization,
            "image_size": list(cfg.image_size),
            "camera_names": list(cfg.camera_names),
            "formalize_language": cfg.formalize_language,
        }

    def export_backend_state_dict(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        result = {}
        for key, tensor in state_dict.items():
            name = strip_prefixes(key)
            if name in result:
                raise RuntimeError(f"Duplicate GR00T deployment key {name}")
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise RuntimeError(f"Non-finite GR00T deployment tensor {key}")
            result[name] = tensor
        if {v.dtype for v in result.values() if v.is_floating_point()} != {torch.float32}:
            raise RuntimeError("GR00T deployment requires non-empty FP32 master weights")
        return result

    def export_deployment_artifacts(
        self, *, source_weights: Path, artifact_dir: Path
    ) -> dict[str, str]:
        deployment = artifact_dir / "deployment"
        deployment.mkdir(parents=True, exist_ok=True)
        self.core_config.to_json_file(deployment / "groot_config.json")
        files = {"groot_config": "deployment/groot_config.json"}
        stats_path = deployment / "assets" / "norm_stats.json"
        if self.adapter.pipeline.stats is None:
            raise ValueError("Resolve GR00T normalization statistics before exporting")
        save_norm_stats(stats_path, self.adapter.pipeline.stats)
        files["norm_stats"] = stats_path.relative_to(artifact_dir).as_posix()
        config_dict = getattr(
            getattr(self.core_model, "backbone", None), "backbone_config_dict", None
        )
        if config_dict is not None:
            (deployment / "backbone_config.json").write_text(
                json.dumps(config_dict(), indent=2) + "\n"
            )
            files["backbone_config"] = "deployment/backbone_config.json"
        folder = deployment / "processor"
        for file in self.adapter.pipeline.save_processor(folder):
            key = (
                "processor_config"
                if file.name == "processor_config.json"
                else f"processor/{file.relative_to(folder)}"
            )
            files[key] = file.relative_to(artifact_dir).as_posix()
        return files

    def save_nexus_weights(self) -> bool:
        return False
