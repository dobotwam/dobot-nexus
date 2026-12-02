"""Model-owned FrameSample configuration and Artifact identity for GR00T-N1.7."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from dobot_nexus.core.artifacts import load_manifest, resolve_artifact
from dobot_nexus.core.config import Config, clone_config, load_config, resolve_checkpoint_artifact
from dobot_nexus.modules.memory.types import MemoryConfig

from ..configuration_groot import _bool
from .feature_store import content_sha256

MODEL_TARGET = "dobot_nexus.models.groot.memory.modeling_memory:GrootMemoryModel"
_PLACEHOLDER_VISION_CKPT = "/path/to/frozen_vision.npz"


def _load_memory_artifact(root, *, mode):
    metadata = load_manifest(root)
    saved = load_config(root / "config_resolved.yaml", expected_task="train").model
    model = metadata.get("model", {})
    targets = (model.get("target"), saved.get("target"))
    if mode == "train" and MODEL_TARGET not in targets:
        return None  # Base GR00T checkpoint with a freshly initialized memory encoder.
    if targets != (MODEL_TARGET, MODEL_TARGET) or "memory" not in saved:
        if mode == "infer":
            raise ValueError("Expected a GrootMemoryModel Artifact.")
        raise ValueError("Artifact memory metadata disagrees with its configuration.")
    trained = asdict(MemoryConfig.from_dict(saved.memory))
    if not trained["vision_sha256"]:
        raise ValueError("Artifact memory.vision_sha256 is required.")
    if model.get("memory") != trained:
        raise ValueError("Artifact memory metadata disagrees with its configuration.")
    bundled = None
    if metadata.get("files", {}).get("memory_vision") == "deployment/memory/vision.npz":
        path = (root / "deployment/memory/vision.npz").resolve()
        if path.is_file() and (mode == "train" or path.is_relative_to(root.resolve())):
            bundled = str(path)
        elif mode == "infer":
            raise FileNotFoundError(f"Bundled memory vision encoder not found: {path}")
    elif mode == "infer":
        raise ValueError("Artifact does not contain its frozen memory vision encoder.")
    reference = saved.get("memory_reference_sha256")
    if mode == "infer" and reference and model.get("memory_reference_sha256") != reference:
        raise ValueError("Artifact reference source metadata disagrees with its configuration.")
    return trained, bundled, reference


def resolve_config(config, *, mode: str) -> tuple[Config, MemoryConfig]:
    if mode not in {"train", "infer"}:
        raise ValueError(f"GR00T Memory mode must be train or infer, got {mode!r}")
    resolved = clone_config(config)
    resolved["task"] = mode
    model = resolved.setdefault("model", Config())
    trained_vision_sha: str | None = None
    allow_override = False
    incoming = model.get("memory", {})
    if not isinstance(incoming, Mapping):
        raise ValueError("model.memory must be a mapping.")
    root = None
    if mode == "train":
        root = resolve_checkpoint_artifact(model.get("checkpoint"))
    elif model.get("artifact"):
        root = resolve_artifact(str(model.artifact))
    artifact = _load_memory_artifact(root, mode=mode) if root is not None else None
    if artifact:
        trained, bundled, reference = artifact
        if mode == "infer":
            unknown = incoming.keys() - trained.keys()
            if unknown:
                raise ValueError(f"Unknown memory configuration fields: {sorted(unknown)}")
            for key, value in incoming.items():
                if key != "vision_checkpoint" and value != trained[key]:
                    raise ValueError(f"Cannot override trained memory.{key}.")
            incoming = {**trained, "vision_checkpoint": bundled}
            if reference and model.get("memory_reference_sha256", reference) != reference:
                raise ValueError("Cannot override the trained memory reference source identity.")
            if reference:
                model["memory_reference_sha256"] = reference
        else:
            if model.get("memory_initialization", "base") == "base":
                model["memory_initialization"] = "trained"
            allow_override = _bool(
                model.get("allow_artifact_codec_override", False),
                "model.allow_artifact_codec_override",
            )
            trained_vision_sha = trained["vision_sha256"]
            overrides = {key: value for key, value in incoming.items() if value is not None}
            for key in overrides.keys() - {"vision_checkpoint", "vision_sha256"}:
                if not allow_override and overrides[key] != trained.get(key):
                    raise ValueError(
                        f"model.memory.{key} conflicts with the Artifact. Set "
                        "model.allow_artifact_codec_override=true for intentional transfer"
                    )
            checkpoint = overrides.get("vision_checkpoint")
            if not checkpoint or str(checkpoint) == _PLACEHOLDER_VISION_CKPT:
                if bundled:
                    overrides["vision_checkpoint"] = bundled
            elif allow_override and not overrides.get("vision_sha256"):
                overrides["vision_sha256"] = ""
            incoming = {**trained, **overrides}

    memory = MemoryConfig.from_dict(incoming)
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
