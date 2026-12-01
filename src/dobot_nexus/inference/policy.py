from __future__ import annotations

import sys
import threading
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from dobot_nexus.core.artifacts import (
    artifact_weight_path,
    load_manifest,
    resolve_artifact,
    verified_artifact_snapshot,
)
from dobot_nexus.core.config import clone_config, load_config
from dobot_nexus.core.contracts import (
    ObservationBatch,
    PolicyOutput,
    RTCGuidanceOptions,
    SamplingOptions,
)
from dobot_nexus.core.import_utils import build_model, import_from_string
from dobot_nexus.inference.session import SessionOptions
from dobot_nexus.modules.rtc import (
    InferRTCConfig,
    blend_action_chunks,
    restore_artifact_rtc_config,
)

_ALLOWED_NUMPY_SCALARS = frozenset(
    np.dtype(code).type for code in np.typecodes["AllInteger"] + np.typecodes["AllFloat"] + "?US"
)


def _snapshot_aux(aux):
    """Snapshot the public metadata types while the model lock is held."""
    memo, cuda_devices = {}, set()
    torch = sys.modules.get("torch")

    def snapshot(value):
        kind = type(value)
        if value is None or kind in (bool, int, float, complex, str, bytes):
            return value
        numpy_scalar = kind in _ALLOWED_NUMPY_SCALARS
        if (numpy_scalar or kind in (np.ndarray, np.void)) and value.dtype.metadata is not None:
            raise TypeError("PolicyOutput.aux does not support NumPy dtype metadata.")
        if numpy_scalar:
            return value
        key = id(value)
        if key in memo:
            return memo[key]
        if kind is bytearray:
            result = bytearray(value)
        elif kind is np.ndarray:
            if value.dtype.hasobject or value.dtype.names is not None:
                raise TypeError("PolicyOutput.aux only supports plain non-object NumPy arrays.")
            result = value.copy(order="K")
            result.setflags(write=value.flags.writeable)
        elif torch is not None and isinstance(value, torch.Tensor):
            if getattr(value, "is_quantized", False):
                raise TypeError("PolicyOutput.aux does not support quantized Torch tensors.")
            if value.is_cuda:
                cuda_devices.add(value.device)
            result = value.detach().clone()
        elif kind in (dict, OrderedDict, MappingProxyType):
            backing = OrderedDict() if kind is OrderedDict else {}
            memo[key] = MappingProxyType(backing) if kind is MappingProxyType else backing
            backing.update((snapshot(k), snapshot(v)) for k, v in value.items())
            return memo[key]
        elif is_dataclass(value) and not isinstance(value, type):
            # Memoize before walking fields to support cycles without invoking user constructors.
            memo[key] = result = object.__new__(kind)
            for field in fields(value):
                object.__setattr__(result, field.name, snapshot(getattr(value, field.name)))
        elif kind is list:
            memo[key] = result = []
            result.extend(snapshot(v) for v in value)
        elif kind in (tuple, set, frozenset):
            result = kind(snapshot(v) for v in value)
        else:
            raise TypeError(f"Unsupported PolicyOutput.aux value type: {kind.__name__}")
        # A tuple reached again through a mutable child may already have been built.
        return memo.setdefault(key, result)

    try:
        return snapshot(aux)
    finally:
        memo.clear()  # Release array and tensor references held by the recursive closure.
        for device in cuda_devices:
            torch.cuda.current_stream(device).synchronize()


def _set_config_path(config, path: str, value) -> None:
    target = config
    parts = path.split(".")
    for part in parts[:-1]:
        if part not in target:
            target[part] = {}
        target = target[part]
    target[parts[-1]] = value


class InferencePolicy:
    """Thread-safe stateless action-chunk policy."""

    def __init__(
        self, config, *, _preloaded_artifact: tuple[Path, dict, Any] | None = None
    ) -> None:
        self.config = clone_config(config)
        self.artifact_dir = None
        self.manifest = None
        artifact = self.config.model.get("artifact")
        snapshot_context = nullcontext()
        if _preloaded_artifact is not None:
            self.artifact_dir, self.manifest, training_config = _preloaded_artifact
            snapshot_context = verified_artifact_snapshot(*_preloaded_artifact)
        elif artifact:
            self.artifact_dir = resolve_artifact(str(artifact))
            self.manifest = load_manifest(self.artifact_dir)
            training_config = load_config(
                self.artifact_dir / "config_resolved.yaml",
                expected_task="train",
                allow_extends=False,
            )
            snapshot_context = verified_artifact_snapshot(
                self.artifact_dir, self.manifest, training_config
            )
        if self.artifact_dir is not None:
            manifest_model = self.manifest.get("model", {})
            if manifest_model.get("target") != training_config.model.target:
                raise ValueError("Artifact model.target disagrees with its saved configuration.")
            self.config.model.target = training_config.model.target
            for key in ("state_dim", "action_dim", "action_horizon"):
                configured = self.config.model.get(key)
                trained = training_config.model[key]
                if manifest_model.get(key, trained) != trained:
                    raise ValueError(f"Artifact {key} disagrees with its saved configuration.")
                if configured is not None and configured != trained:
                    raise ValueError(
                        f"Inference model.{key}={configured} does not match "
                        f"artifact value {trained}."
                    )
                self.config.model[key] = trained
            restored_config = clone_config(training_config)
            if "data" in restored_config:
                requested = self.config.get("data")
                if requested:
                    target = import_from_string(training_config.model.target)
                    validate = getattr(target, "validate_artifact_data_overrides", None)
                    if validate is not None:
                        validate(requested, restored_config.data)
                self.config.data = restored_config.data
            if "backend" in restored_config.model:
                self.config.model.backend = restored_config.model.backend
            if "io" in training_config.model:
                self.config.model.io = clone_config(training_config).model.io
            restore_artifact_rtc_config(self.config.model, training_config.model, manifest_model)
            if "dependencies" not in self.config and "dependencies" in training_config:
                self.config.dependencies = clone_config(training_config).dependencies
            files = self.manifest.get("files", {})
            if files.get("norm_stats"):
                self.config.data.norm_stats_path = str(
                    (self.artifact_dir / files["norm_stats"]).resolve()
                )
            # Backward compatibility for v1 Pi0.5 artifacts. New artifacts use
            # the generic model_assets map with data.tokenizer_path.
            if files.get("tokenizer"):
                self.config.setdefault("data", {})["tokenizer_path"] = str(
                    (self.artifact_dir / files["tokenizer"]).resolve()
                )
            for config_path, relative_path in files.get("model_assets", {}).items():
                _set_config_path(
                    self.config,
                    str(config_path),
                    str((self.artifact_dir / relative_path).resolve()),
                )
            self.config.model.artifact = str(self.artifact_dir)
        with snapshot_context:
            if self.artifact_dir is not None:
                self.config.model.checkpoint = str(artifact_weight_path(self.artifact_dir))
            self.model = build_model(self.config, mode="infer")
        if self.artifact_dir is not None and self.manifest is not None:
            nexus_weights = self.manifest.get("files", {}).get("nexus_weights")
            if nexus_weights:
                import torch

                state_dict = torch.load(
                    self.artifact_dir / nexus_weights,
                    map_location="cpu",
                    weights_only=True,
                )
                self.model.load_state_dict(state_dict, strict=True)
        rtc = self.config.get("inference", {}).get("rtc")
        if not self.supports_rtc and (rtc is None or isinstance(rtc, dict)):
            rtc = {"mode": "off", **(rtc or {})}
        self.rtc_config = InferRTCConfig.from_mapping(
            rtc,
            action_horizon=self.spec.action_horizon,
        )
        if not self.supports_rtc and (
            self.rtc_config.enabled
            or self.rtc_config.async_execution
            or self.rtc_config.mode != "off"
        ):
            raise ValueError(f"Model {self.spec.model_name!r} does not support RTC.")
        requested_device = str(self.config.get("runtime", {}).get("device", "auto"))
        if requested_device == "auto":
            import torch

            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = requested_device
        self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)
        self._lock = threading.RLock()
        self._loaded = True

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def spec(self):
        return self.model.policy_spec

    def _native_rtc_modes(self) -> tuple[str, ...]:
        modes = getattr(self.model, "rtc_modes", ())
        if isinstance(modes, tuple) and all(isinstance(item, str) for item in modes):
            return modes
        return ()

    @property
    def rtc_modes(self) -> tuple[str, ...]:
        native = self._native_rtc_modes()
        if native == ("off",):
            return native
        return tuple(dict.fromkeys(("off", "blend", *native)))

    @property
    def supports_rtc(self) -> bool:
        return any(mode != "off" for mode in self.rtc_modes)

    def resolve_rtc_mode(self, requested_mode: str = "auto") -> str:
        mode = str(requested_mode).lower()
        if mode == "off":
            return "off"
        if not self.supports_rtc:
            raise ValueError(f"Model {self.spec.model_name!r} does not support RTC mode={mode!r}.")
        native = self._native_rtc_modes()
        if mode == "auto":
            return native[0] if native else "blend"
        if mode == "blend" or mode in native:
            return mode
        raise ValueError(
            f"Model {self.spec.model_name!r} does not support native RTC mode={mode!r}; "
            f"supported native modes={list(native)} (or use mode='blend')."
        )

    @property
    def metadata(self) -> dict:
        payload = self.spec.to_dict()
        payload.update(
            {
                "device": self.device,
                "artifact": str(self.artifact_dir) if self.artifact_dir else None,
            }
        )
        if self.rtc_config.enabled or self._native_rtc_modes():
            payload["rtc"] = {
                "enabled": self.rtc_config.enabled,
                "default_mode": self.resolve_rtc_mode(self.rtc_config.mode),
                "native_modes": list(self._native_rtc_modes()),
            }
        return payload

    def load(self) -> None:
        """Compatibility lifecycle hook; construction performs the actual load."""
        self._loaded = True

    def _resolve_rtc_options(
        self,
        explicit_rtc: RTCGuidanceOptions | None,
        *,
        batch_size: int,
    ) -> tuple[RTCGuidanceOptions | None, str]:
        if explicit_rtc is not None and not self.supports_rtc:
            self.resolve_rtc_mode(explicit_rtc.mode)
        if explicit_rtc is None or not explicit_rtc.active:
            return None, "off"
        prefix = explicit_rtc.prefix_actions
        if prefix.shape[2] != self.spec.action_dim:
            raise ValueError(
                f"RTC prefix_actions expects action_dim={self.spec.action_dim}, "
                f"got {prefix.shape[2]}."
            )
        if prefix.shape[0] not in (1, batch_size):
            raise ValueError(
                f"RTC prefix_actions batch {prefix.shape[0]} does not match "
                f"observation batch {batch_size}."
            )
        if explicit_rtc.inference_delay >= self.spec.action_horizon:
            raise ValueError(
                f"RTC inference_delay ({explicit_rtc.inference_delay}) must be < "
                f"action_horizon ({self.spec.action_horizon})."
            )
        requested = (
            self.rtc_config.mode
            if explicit_rtc.mode == "auto" and self.rtc_config.enabled
            else explicit_rtc.mode
        )
        resolved_mode = self.resolve_rtc_mode(requested)
        exec_horizon = explicit_rtc.execution_horizon
        if exec_horizon is None:
            exec_horizon = (
                self.rtc_config.execution_horizon
                if self.rtc_config.enabled
                else min(self.spec.action_horizon, max(explicit_rtc.inference_delay + 8, 10))
            )
        exec_horizon = min(int(exec_horizon), int(self.spec.action_horizon))
        resolved = replace(
            explicit_rtc,
            mode=resolved_mode,
            prefix_actions=prefix[:, : self.spec.action_horizon],
            execution_horizon=exec_horizon,
        )
        return resolved, resolved_mode

    def predict_chunk(
        self,
        observation: ObservationBatch | dict,
        options: SamplingOptions | None = None,
    ) -> PolicyOutput:
        if not self.loaded:
            raise RuntimeError("Policy is closed.")
        canonical = ObservationBatch.from_value(observation)
        if canonical.state.shape[-1] != self.spec.state_dim:
            raise ValueError(
                f"Policy expects state_dim={self.spec.state_dim}, got {canonical.state.shape[-1]}."
            )
        missing = sorted(set(self.spec.camera_names) - set(canonical.images))
        if missing:
            raise KeyError(f"Policy observation is missing cameras: {missing}.")
        base_options = (
            SamplingOptions(
                seed=self.config.get("inference", {}).get("seed"),
                num_steps=self.config.get("inference", {}).get("num_steps"),
            )
            if options is None
            else options
        )
        resolved_rtc, rtc_mode = self._resolve_rtc_options(
            getattr(base_options, "rtc", None), batch_size=canonical.batch_size
        )
        model_options = replace(
            base_options,
            rtc=resolved_rtc if rtc_mode in {"prefix", "guided"} else None,
        )
        with self._lock:
            output = self.model.predict_action_chunk(canonical, model_options)
            # The backend may overwrite any of these fields on the next call.
            actions_copy = output.actions.copy()
            aux_snapshot = _snapshot_aux(output.aux)
            if rtc_mode == "blend" and resolved_rtc is not None:
                actions_copy = blend_action_chunks(
                    actions_copy,
                    resolved_rtc.prefix_actions,
                    inference_delay=resolved_rtc.inference_delay,
                    execution_horizon=resolved_rtc.execution_horizon or self.spec.action_horizon,
                    schedule=resolved_rtc.prefix_schedule,
                )
                if isinstance(aux_snapshot, dict):
                    aux_snapshot = {
                        **aux_snapshot,
                        "rtc": {
                            "mode": "blend",
                            "inference_delay": int(resolved_rtc.inference_delay),
                            "execution_horizon": int(
                                resolved_rtc.execution_horizon or self.spec.action_horizon
                            ),
                        },
                    }
            output = replace(
                output,
                actions=actions_copy,
                valid_mask=None if output.valid_mask is None else output.valid_mask.copy(),
                timing=output.timing.copy(),
                aux=aux_snapshot,
            )
        expected = (canonical.batch_size, self.spec.action_horizon, self.spec.action_dim)
        if output.actions.shape != expected:
            raise ValueError(
                f"Policy returned actions with shape {output.actions.shape}; expected {expected}."
            )
        return output

    def resolve_session_options(self, options=None) -> SessionOptions:
        if options is None:
            options = SessionOptions(
                execute_steps=int(
                    self.config.get("inference", {}).get("execute_steps", self.spec.action_horizon)
                ),
                seed=self.config.get("inference", {}).get("seed"),
                num_steps=self.config.get("inference", {}).get("num_steps"),
                rtc=self.rtc_config if self.rtc_config.enabled else None,
            )
        return options

    def validate_session_options(self, options: SessionOptions) -> None:
        rtc = options.rtc
        if not self.supports_rtc and rtc is not None and (
            rtc.enabled or rtc.async_execution or rtc.mode != "off"
        ):
            raise ValueError("Policy does not support RTC sessions.")
        validate = getattr(self.model, "validate_session_options", None)
        if validate is not None:
            validate(options)

    def create_session(self, options=None):
        from dobot_nexus.inference.session import AsyncPolicySession, PolicySession

        options = self.resolve_session_options(options)
        if options.rtc is not None and options.rtc.enabled and options.rtc.async_execution:
            return AsyncPolicySession(self, options)
        return PolicySession(self, options)

    def warmup(self, observation: ObservationBatch | dict | None = None) -> PolicyOutput:
        if observation is None:
            height, width = self.spec.image_size
            observation = ObservationBatch(
                images={
                    name: np.zeros((1, height, width, 3), dtype=np.uint8)
                    for name in self.spec.camera_names
                },
                state=np.zeros((1, self.spec.state_dim), dtype=np.float32),
                prompt=["warm up"],
                control=getattr(self.model, "warmup_control", dict)(),
            )
        return self.predict_chunk(observation, SamplingOptions(
            seed=0, num_steps=self.config.get("inference", {}).get("num_steps")
        ))

    def close(self) -> None:
        self._loaded = False


def load_policy(config) -> InferencePolicy:
    return InferencePolicy(config)
