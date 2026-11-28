from __future__ import annotations

import logging
import time

import torch

from dobot_nexus.core.contracts import (
    ObservationBatch,
    PolicyOutput,
    PolicySpec,
    SamplingOptions,
    TrainOutput,
)
from dobot_nexus.models.base import BaseVLAModule
from dobot_nexus.models.pi05.configuration_pi05 import Pi05Config
from dobot_nexus.models.pi05.data_adapter_pi05 import Pi05DataAdapter
from dobot_nexus.models.pi05.torch_core.source import load_core_source
from dobot_nexus.models.pi05.training import load_core_checkpoint
from dobot_nexus.modules.rtc import (
    blend_action_chunks,
    guided_denoise_step,
    masked_rtc_loss,
    rtc_training_metrics,
    sample_inference_delays,
)

_LOGGER = logging.getLogger(__name__)


class Pi05Model(BaseVLAModule):
    """Reference Pi0.5 implementation of the public Nexus model contract."""

    def __init__(self, config, *, mode: str) -> None:
        super().__init__()
        if mode not in {"train", "infer"}:
            raise ValueError(f"Pi05Model mode must be 'train' or 'infer', got {mode!r}.")
        self.root_config = config
        self.mode = mode
        self.pi05_config = Pi05Config.from_config(config, mode=mode)
        if mode == "infer":
            _LOGGER.info("Pi0.5 inference parameters=%s compute=%s autocast=%s enabled=%s",
                         self.pi05_config.parameter_precision, self.pi05_config.precision,
                         self.pi05_config.autocast, self.pi05_config.inference_autocast_enabled)
        self.inference_backend = self.pi05_config.inference_backend
        self.core_source = None
        self.core_model = None
        self.loaded_checkpoint = None
        self.torch_engine = None

        self.core_source = load_core_source()
        core_config = self.core_source.Pi0Config(**self.pi05_config.core_kwargs())
        with torch.device("meta"):
            self.core_model = core_config.create()
            if mode == "train":
                from dobot_nexus.models.pi05.training.compile import configure_training_compile

                configure_training_compile(
                    self.core_model, enabled=self.pi05_config.torch_compile
                )
            self._configure_core()
            if self.pi05_config.autocast == "off":
                from dobot_nexus.models.pi05.torch_core.numerics import configure_input_dtype_linears

                configure_input_dtype_linears(self.core_model)
        self.loaded_checkpoint = self._load_core_checkpoint()
        meta_parameters = [
            name for name, value in self.core_model.named_parameters() if value.is_meta
        ]
        if meta_parameters:
            raise RuntimeError(
                "Pi0.5 checkpoint left uninitialized parameters: "
                + ", ".join(meta_parameters[:8])
            )
        # RLinf keeps FP32 optimizer-master parameters and lets mixed
        # precision cast them to BF16 only while executing operators.
        self.core_model.to(dtype=self.pi05_config.parameter_torch_dtype)
        if mode == "train":
            parameter_dtypes = {value.dtype for value in self.core_model.parameters()}
            if parameter_dtypes != {torch.float32}:
                raise RuntimeError(
                    "RLinf-aligned Pi0.5 training requires every trainable parameter "
                    f"to remain FP32, got {sorted(str(item) for item in parameter_dtypes)}."
                )
        if mode == "train" and bool(
            config.get("train", {}).get("gradient_checkpointing", True)
        ):
            self.core_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.adapter = self._build_adapter(self.core_source.Observation)

    @property
    def rtc_modes(self) -> tuple[str, ...]:
        if self.pi05_config.rtc.enabled:
            return ("prefix", "guided", "blend")
        return ("guided", "prefix", "blend")

    def reset_inference_acceleration(self) -> None:
        """Release captured storage before changing the core's device/weights."""
        if self.torch_engine is not None:
            self.torch_engine.clear()
            self.torch_engine = None

    def _apply(self, fn, recurse=True):
        self.reset_inference_acceleration()
        return super()._apply(fn, recurse=recurse)

    def train(self, mode=True):
        if mode:
            self.reset_inference_acceleration()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self.reset_inference_acceleration()
        return super()._load_from_state_dict(*args, **kwargs)

    def _configure_core(self) -> None:
        """Pi0.5-private construction point, before materialization/loading."""
        if self.pi05_config.operator_numerics == "openpi":
            from dobot_nexus.models.pi05.torch_core.numerics import apply_openpi_numerics

            apply_openpi_numerics(self.core_model, self.core_source)

    def _load_core_checkpoint(self):
        return load_core_checkpoint(
            self.core_model, self.pi05_config.checkpoint,
            allow_action_expansion=self.mode == "train",
        )

    def _build_adapter(self, observation_type):
        return Pi05DataAdapter(self.pi05_config, self.root_config, observation_type)

    @classmethod
    def from_config(cls, config, *, mode: str) -> Pi05Model:
        return cls(config, mode=mode)

    def build_train_dataloader(self, config):
        if self.mode != "train":
            raise RuntimeError("A Pi0.5 inference module cannot build a training dataloader.")
        loader, self.resolved_data_config = self.adapter.pipeline.build_dataloader()
        # Extensions construct from a cloned config. Persist shared defaults to
        # the Trainer's config as well, so Artifact config and metadata agree.
        config.model.pop("jax_export_base_checkpoint", None)
        config.model["operator_numerics"] = self.pi05_config.operator_numerics
        config.model["max_token_len"] = self.pi05_config.max_token_len
        config.model["training_recipe"] = self.root_config.model.training_recipe
        if self.pi05_config.rtc.enabled or "rtc" in config.model:
            config.model["rtc"] = self.pi05_config.rtc.to_dict()
        return loader

    def training_step(self, batch) -> TrainOutput:
        """Compute the reference or RTC prefix-conditioned flow-matching objective."""
        if self.mode != "train":
            raise RuntimeError("training_step is only available in train mode.")
        assert self.core_model is not None
        device = batch["actions"].device
        # Trainer seeds each rank and saves/restores these CPU/CUDA RNG states.
        # Do not re-seed per step or maintain an uncheckpointed model RNG.
        rng = (torch.cuda.default_generators[device.index]
               if device.type == "cuda" else torch.default_generator)
        if not self.pi05_config.rtc.enabled:
            loss_per_step = self.core_model.compute_loss(
                batch["observation"], batch["actions"], train=True, rng=rng,
                **batch.get("model_kwargs", {}),
            )
            loss = loss_per_step.mean()
            return TrainOutput(
                loss=loss,
                metrics={
                    "bc_loss": loss.detach(),
                    "flow_loss": loss.detach(),
                },
            )

        batch_size, horizon = int(batch["actions"].shape[0]), int(batch["actions"].shape[1])
        delay_seed = int(torch.randint(0, 2**63 - 1, (1,), device=device, generator=rng).item())
        delay_rng = torch.Generator(device=device).manual_seed(delay_seed)
        delays = sample_inference_delays(
            batch_size,
            horizon,
            self.pi05_config.rtc,
            generator=delay_rng,
            device=device,
        )
        loss_per_step = self.core_model.compute_loss(
            batch["observation"],
            batch["actions"],
            train=True,
            rng=rng,
            rtc_delays=delays,
            **batch.get("model_kwargs", {}),
        )
        step_indices = torch.arange(horizon, device=device, dtype=torch.long)[None, :]
        loss_mask = step_indices >= delays[:, None]
        loss = masked_rtc_loss(loss_per_step, loss_mask)
        valid_tokens = loss_mask.detach().to(dtype=torch.float32).sum()
        total_tokens = torch.tensor(float(loss_mask.numel()), device=device, dtype=torch.float32)
        return TrainOutput(
            loss=loss,
            metrics={
                "bc_loss": loss.detach(),
                "flow_loss": loss.detach(),
                **rtc_training_metrics(delays, loss_mask),
            },
            aux={
                "loss_valid_tokens": valid_tokens,
                "loss_total_tokens": total_tokens,
            },
        )

    def predict_action_chunk(
        self,
        observation: ObservationBatch,
        options: SamplingOptions,
    ) -> PolicyOutput:
        if self.mode != "infer":
            raise RuntimeError("predict_action_chunk is only available in infer mode.")
        assert self.core_model is not None
        rtc = getattr(options, "rtc", None)
        rtc_mode = "off"
        if rtc is not None and rtc.active:
            rtc_mode = self.rtc_modes[0] if rtc.mode == "auto" else rtc.mode

        num_steps = int(options.num_steps or self.pi05_config.num_steps)
        if num_steps <= 0:
            raise ValueError("SamplingOptions.num_steps must be positive.")

        parameter = next(self.core_model.parameters())
        compute_dtype = self.pi05_config.torch_dtype
        autocast_enabled = (
            self.pi05_config.autocast == "auto"
            and parameter.dtype != compute_dtype
            and compute_dtype != torch.float32
        )
        rtc_aux: dict[str, object] | None = None

        if rtc_mode == "guided" and rtc is not None:
            if not hasattr(self.adapter, "encode_prefix_actions"):
                raise RuntimeError("Pi0.5 guided RTC requires adapter.encode_prefix_actions.")
            # Disable any caller-level torch.inference_mode() before constructing
            # observation, KV-cache, noise, or prefix tensors used by autograd VJP.
            with torch.inference_mode(False), torch.no_grad():
                encoded = self.adapter.move_encoded(
                    self.adapter.encode_observation(observation), parameter.device
                )
                generator = None
                if options.seed is not None:
                    generator = torch.Generator(device=parameter.device)
                    generator.manual_seed(int(options.seed))
                noise = options.noise
                if noise is not None:
                    noise = torch.as_tensor(
                        noise,
                        device=parameter.device,
                        dtype=getattr(self.core_model, "sampling_noise_dtype", torch.float32),
                    )
                    if noise.is_inference():
                        noise = noise.clone()
                    if noise.ndim == 2:
                        noise = noise[None]
                    expected_noise = (
                        observation.batch_size,
                        self.pi05_config.action_horizon,
                        self.pi05_config.model_action_dim,
                    )
                    if tuple(noise.shape) != expected_noise:
                        raise ValueError(
                            f"Pi0.5 Torch noise must have shape {expected_noise} or "
                            f"{expected_noise[1:]}, got {tuple(noise.shape)}."
                        )
                started = time.perf_counter()
                prefix_tensor, valid_len = self.adapter.encode_prefix_actions(
                    rtc.prefix_actions, encoded.raw_state, parameter.device
                )
                exec_horizon = min(
                    int(
                        rtc.execution_horizon
                        if rtc.execution_horizon is not None
                        else max(int(rtc.inference_delay) + 8, 10)
                    ),
                    valid_len,
                    self.pi05_config.action_horizon,
                )
                eff_delay = min(int(rtc.inference_delay), exec_horizon)

                def _guided_step(x_t, t_val, denoiser_fn):
                    return guided_denoise_step(
                        x_t,
                        time=t_val,
                        prefix_actions=prefix_tensor[:, :valid_len],
                        inference_delay=eff_delay,
                        execution_horizon=exec_horizon,
                        denoiser_fn=denoiser_fn,
                        valid_action_dim=self.pi05_config.action_dim,
                        schedule=rtc.prefix_schedule,
                        max_guidance_weight=rtc.max_guidance_weight,
                    )

                with torch.autocast(
                    device_type=parameter.device.type,
                    dtype=compute_dtype,
                    enabled=autocast_enabled,
                ):
                    actions = self.core_model.sample_actions(
                        encoded.observation,
                        num_steps=num_steps,
                        noise=noise,
                        rng=generator,
                        _step_fn=_guided_step,
                        _cache_memory=getattr(self.core_model, "memory_encoder", None) is not None,
                        **encoded.model_kwargs,
                    )
            rtc_aux = {
                "mode": "guided",
                "inference_delay": eff_delay,
                "execution_horizon": exec_horizon,
            }
        else:
            encoded = self.adapter.move_encoded(
                self.adapter.encode_observation(observation), parameter.device
            )
            generator = None
            if options.seed is not None:
                generator = torch.Generator(device=parameter.device)
                generator.manual_seed(int(options.seed))
            noise = options.noise
            if noise is not None:
                noise = torch.as_tensor(
                    noise,
                    device=parameter.device,
                    # Match sample_actions' generated noise and the JAX boundary.
                    # Casting supplied noise to the weight dtype also quantizes
                    # the Euler state and changes the fixed-noise parity test.
                    dtype=getattr(self.core_model, "sampling_noise_dtype", torch.float32),
                )
                if noise.ndim == 2:
                    noise = noise[None]
                expected_noise = (
                    observation.batch_size,
                    self.pi05_config.action_horizon,
                    self.pi05_config.model_action_dim,
                )
                if tuple(noise.shape) != expected_noise:
                    raise ValueError(
                        f"Pi0.5 Torch noise must have shape {expected_noise} or "
                        f"{expected_noise[1:]}, got {tuple(noise.shape)}."
                    )
            started = time.perf_counter()
            if self.torch_engine is None:
                from dobot_nexus.models.pi05.openpi_torch import TorchPi05Engine

                self.torch_engine = TorchPi05Engine(
                    self.core_model,
                    compile=self.pi05_config.torch_compile,
                    cuda_graph=self.pi05_config.cuda_graph,
                    compile_mode=self.pi05_config.torch_compile_mode,
                    preserve_precision=self.pi05_config.torch_compile_preserve_precision,
                    max_graphs=self.pi05_config.cuda_graph_max_entries,
                )
            extra_sample_kwargs: dict[str, object] = {}
            if rtc_mode == "prefix" and rtc is not None:
                if not hasattr(self.adapter, "encode_prefix_actions"):
                    raise RuntimeError("Pi0.5 prefix RTC requires adapter.encode_prefix_actions.")
                prefix_tensor, valid_len = self.adapter.encode_prefix_actions(
                    rtc.prefix_actions, encoded.raw_state, parameter.device
                )
                eff_delay = min(
                    int(rtc.inference_delay), valid_len, self.pi05_config.action_horizon
                )
                if eff_delay > 0:
                    extra_sample_kwargs["prefix_actions"] = prefix_tensor
                    extra_sample_kwargs["inference_delay"] = eff_delay
                rtc_aux = {"mode": "prefix", "inference_delay": eff_delay}

            with torch.inference_mode(), torch.autocast(
                device_type=parameter.device.type,
                dtype=compute_dtype,
                enabled=autocast_enabled,
            ):
                actions = self.torch_engine.sample_actions(
                    encoded.observation,
                    num_steps=num_steps,
                    noise=noise,
                    rng=generator,
                    **extra_sample_kwargs,
                    **encoded.model_kwargs,
                )

        # Copying to the host is the completion boundary, just as in the JAX
        # engine. Graph replay otherwise reports only CPU dispatch latency.
        host_actions = actions.detach().to(device="cpu", dtype=torch.float32).numpy()
        model_ms = (time.perf_counter() - started) * 1000.0
        decode_aux: dict[str, object] = {"raw_state": encoded.raw_state}
        if rtc_aux is not None:
            decode_aux["rtc"] = rtc_aux
        output = self.adapter.decode_actions(host_actions, aux=decode_aux)
        if rtc_mode == "blend" and rtc is not None:
            exec_horizon = min(
                int(
                    rtc.execution_horizon
                    if rtc.execution_horizon is not None
                    else max(int(rtc.inference_delay) + 8, 10)
                ),
                self.pi05_config.action_horizon,
            )
            output.actions = blend_action_chunks(
                output.actions,
                rtc.prefix_actions,
                inference_delay=rtc.inference_delay,
                execution_horizon=exec_horizon,
                schedule=rtc.prefix_schedule,
            )
            output.aux["rtc"] = {
                "mode": "blend",
                "inference_delay": int(rtc.inference_delay),
                "execution_horizon": exec_horizon,
            }
        output.timing.update({
            "model_ms": model_ms,
            "total_ms": (time.perf_counter() - started) * 1000.0,
        })
        return output

    @property
    def policy_spec(self) -> PolicySpec:
        return PolicySpec(
            model_name="pi05",
            implementation="pi05-pytorch",
            camera_names=self.pi05_config.camera_names,
            state_dim=self.pi05_config.state_dim,
            action_dim=self.pi05_config.action_dim,
            action_horizon=self.pi05_config.action_horizon,
            image_size=self.pi05_config.image_size,
        )

    @property
    def inference_metadata(self) -> dict:
        return {
            "backend": "torch",
            "autocast": self.pi05_config.autocast,
            "autocast_enabled": (
                self.pi05_config.autocast == "auto"
                and next(self.core_model.parameters()).dtype != self.pi05_config.torch_dtype
                and self.pi05_config.torch_dtype != torch.float32
            ),
            **(self.torch_engine.metadata if self.torch_engine is not None else {
                "torch_compile": self.pi05_config.torch_compile,
                "cuda_graph": self.pi05_config.cuda_graph,
            }),
            "operator_source": (
                str(self.core_source.core_dir) if self.core_source is not None else None
            ),
            "operator_revision": (
                self.core_source.revision if self.core_source is not None else None
            ),
            "operator_embedded": (
                self.core_source.embedded if self.core_source is not None else None
            ),
        }

    def artifact_assets(self) -> dict[str, str]:
        return {"data.tokenizer_path": str(self.adapter.pipeline.tokenizer_path)}

    def artifact_metadata(self) -> dict:
        metadata = super().artifact_metadata()
        metadata.update(
            {
                "model_action_dim": self.pi05_config.model_action_dim,
                "max_token_len": self.pi05_config.max_token_len,
                "compute_precision": self.pi05_config.precision,
                "parameter_precision": self.pi05_config.parameter_precision,
                "operator_numerics": self.pi05_config.operator_numerics,
                "normalization": self.adapter.pipeline.normalization,
            }
        )
        if self.core_source is not None:
            metadata.update(
                {
                    "operator_source": str(self.core_source.core_dir),
                    "operator_revision": self.core_source.revision,
                    "operator_embedded": self.core_source.embedded,
                }
            )
        if self.root_config.get("model", {}).get("training_recipe"):
            metadata["training_recipe"] = self.root_config["model"]["training_recipe"]
        if self.pi05_config.rtc.enabled:
            metadata["rtc"] = self.pi05_config.rtc.to_dict()
        return metadata

    def export_backend_state_dict(
        self, state_dict: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Save bare Pi0 keys so artifacts do not depend on a wrapper class."""
        core_state: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            normalized = key
            while normalized.startswith(("module.", "_orig_mod.", "_fsdp_wrapped_module.")):
                normalized = normalized.split(".", 1)[1]
            if normalized.startswith("core_model."):
                core_state[normalized.removeprefix("core_model.")] = value
        if not core_state:
            raise RuntimeError("No core_model.* tensors were found in the Pi0.5 state dict.")
        floating_dtypes = {
            value.dtype for value in core_state.values() if value.is_floating_point()
        }
        if floating_dtypes != {torch.float32}:
            raise RuntimeError(
                "Pi0.5 artifacts require FP32 training weights; "
                f"got {sorted(str(item) for item in floating_dtypes)}."
            )
        return core_state

    def save_nexus_weights(self) -> bool:
        # Torch inference restores deployment/pytorch/full_weights.pt directly.
        return False
