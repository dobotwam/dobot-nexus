"""Model-owned FrameSample configuration and Artifact identity for GR00T-N1.7."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from dobot_nexus.core.config import Config, clone_config
from dobot_nexus.modules.memory.types import MemoryConfig

from ..configuration_groot import _bool, resolve_checkpoint_artifact
from .feature_store import content_sha256

MODEL_TARGET = "dobot_nexus.models.groot.memory.modeling_memory:GrootMemoryModel"
_PLACEHOLDER_VISION_CKPT = "/path/to/frozen_vision.npz"


def resolve_config(config, *, mode: str) -> tuple[Config, MemoryConfig]:
    if mode not in {"train", "infer"}:
        raise ValueError(f"GR00T Memory mode must be train or infer, got {mode!r}")
    resolved = clone_config(config)
    resolved["task"] = mode
    model = resolved.setdefault("model", Config())
    trained_vision_sha: str | None = None
    allow_override = False
    if mode == "infer" and model.get("artifact"):
        from dobot_nexus.core.artifacts import load_manifest, resolve_artifact
        from dobot_nexus.core.config import load_config

        root = resolve_artifact(str(model.artifact))
        manifest = load_manifest(root)
        saved = load_config(root / "config_resolved.yaml", expected_task="train")
        if (
            manifest.get("model", {}).get("target") != MODEL_TARGET
            or saved.model.get("target") != MODEL_TARGET
        ):
            raise ValueError("Expected a GrootMemoryModel Artifact.")
        trained = MemoryConfig.from_dict(saved.model.memory)
        if not trained.vision_sha256:
            raise ValueError("Artifact memory.vision_sha256 is required.")
        raw_incoming = model.get("memory", {})
        if not isinstance(raw_incoming, Mapping):
            raise ValueError("model.memory must be a mapping.")
        incoming = dict(raw_incoming)
        trained_dict = asdict(trained)
        unknown = set(incoming) - set(trained_dict)
        if unknown:
            raise ValueError(f"Unknown memory configuration fields: {sorted(unknown)}")
        for key, value in incoming.items():
            if key != "vision_checkpoint" and value != trained_dict.get(key):
                raise ValueError(f"Cannot override trained memory.{key}.")
        if manifest["model"].get("memory") != trained_dict:
            raise ValueError("Artifact memory metadata disagrees with its configuration.")
        vision_rel = manifest.get("files", {}).get("memory_vision")
        if vision_rel != "deployment/memory/vision.npz":
            raise ValueError("Artifact does not contain its frozen memory vision encoder.")
        vision_path = (root / vision_rel).resolve()
        if not vision_path.is_relative_to(root.resolve()) or not vision_path.is_file():
            raise FileNotFoundError(f"Bundled memory vision encoder not found: {vision_path}")
        spec = {**trained_dict, "vision_checkpoint": str(vision_path)}
        model["memory"] = Config(spec)
        trained_source = saved.model.get("memory_reference_sha256")
        if trained_source:
            if manifest["model"].get("memory_reference_sha256") != trained_source:
                raise ValueError(
                    "Artifact reference source metadata disagrees with its configuration."
                )
            if model.get("memory_reference_sha256", trained_source) != trained_source:
                raise ValueError("Cannot override the trained memory reference source identity.")
            model["memory_reference_sha256"] = trained_source
    else:
        raw_memory = model.get("memory", {})
        if not isinstance(raw_memory, Mapping):
            raise ValueError("model.memory must be a mapping.")
        memory_dict = dict(raw_memory)
        if mode == "train":
            artifact_root = resolve_checkpoint_artifact(model.get("checkpoint"))
            if artifact_root is not None:
                from dobot_nexus.core.artifacts import load_manifest
                from dobot_nexus.core.config import load_config

                manifest = load_manifest(artifact_root)
                saved = load_config(artifact_root / "config_resolved.yaml", expected_task="train")
                is_memory_artifact = (
                    manifest.get("model", {}).get("target") == MODEL_TARGET
                    or saved.model.get("target") == MODEL_TARGET
                )
                if is_memory_artifact:
                    if (
                        manifest.get("model", {}).get("target") != MODEL_TARGET
                        or saved.model.get("target") != MODEL_TARGET
                        or "memory" not in saved.model
                    ):
                        raise ValueError(
                            "Artifact memory metadata disagrees with its configuration."
                        )
                    allow_override = _bool(
                        model.get("allow_artifact_codec_override", False),
                        "model.allow_artifact_codec_override",
                    )
                    trained = MemoryConfig.from_dict(saved.model.memory)
                    if not trained.vision_sha256:
                        raise ValueError("Artifact memory.vision_sha256 is required.")
                    trained_dict = asdict(trained)
                    if manifest.get("model", {}).get("memory") != trained_dict:
                        raise ValueError(
                            "Artifact memory metadata disagrees with its configuration."
                        )
                    trained_vision_sha = trained.vision_sha256
                    vision_rel = manifest.get("files", {}).get("memory_vision")
                    bundled = (
                        (artifact_root / vision_rel).resolve()
                        if vision_rel == "deployment/memory/vision.npz"
                        else None
                    )
                    configured_ckpt = memory_dict.get("vision_checkpoint")
                    explicit_sha = memory_dict.get("vision_sha256")
                    is_unset = (
                        not configured_ckpt
                        or str(configured_ckpt) == _PLACEHOLDER_VISION_CKPT
                    )
                    if bundled is not None and bundled.is_file() and is_unset:
                        memory_dict["vision_checkpoint"] = str(bundled)
                    for key, value in memory_dict.items():
                        if (
                            key not in {"vision_checkpoint", "vision_sha256"}
                            and value is not None
                            and value != trained_dict.get(key)
                            and not allow_override
                        ):
                            raise ValueError(
                                f"model.memory.{key} conflicts with the Artifact. Set "
                                "model.allow_artifact_codec_override=true for intentional transfer"
                            )
                    non_null = {k: v for k, v in memory_dict.items() if v is not None}
                    if allow_override and not is_unset and not explicit_sha:
                        non_null["vision_sha256"] = ""
                    memory_dict = {**trained_dict, **non_null}
        model["memory"] = Config(memory_dict)

    memory = MemoryConfig.from_dict(model["memory"])
    if not memory.vision_checkpoint:
        raise ValueError(
            "model.memory.vision_checkpoint must name the fixed SigLIP .npz checkpoint."
        )
    vision_file = Path(memory.vision_checkpoint).expanduser().resolve()
    digest = content_sha256(vision_file)
    if memory.vision_sha256 and digest != memory.vision_sha256:
        raise ValueError("Fixed memory vision checkpoint content does not match vision_sha256.")
    if trained_vision_sha and digest != trained_vision_sha and not allow_override:
        raise ValueError(
            "model.memory.vision_checkpoint conflicts with the Artifact's trained encoder. "
            "Set model.allow_artifact_codec_override=true for intentional transfer"
        )
    model["memory"] = Config(
        {**asdict(memory), "vision_checkpoint": str(vision_file), "vision_sha256": digest}
    )
    data = resolved.setdefault("data", Config())
    if data.setdefault("normalization", "quantile") != "quantile":
        raise ValueError("FrameSample v1 requires data.normalization='quantile'.")
    return resolved, MemoryConfig.from_dict(model["memory"])
