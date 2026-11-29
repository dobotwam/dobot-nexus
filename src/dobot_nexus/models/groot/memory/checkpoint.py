"""GR00T Memory checkpoint materialization and frozen vision bundling."""

from __future__ import annotations

import shutil
from pathlib import Path

from ..training.checkpoint import is_memory_key, load_groot_checkpoint
from .feature_store import content_sha256

__all__ = ["export_memory_artifacts", "is_memory_key", "load_memory_checkpoint"]


def load_memory_checkpoint(
    core_model,
    checkpoint=None,
    *,
    backbone_path=None,
    select_layer=None,
    init_from_backbone_only=False,
    allow_initialization=False,
    mode="train",
):
    return load_groot_checkpoint(
        core_model,
        checkpoint,
        backbone_path=backbone_path,
        select_layer=select_layer,
        init_from_backbone_only=init_from_backbone_only,
        allow_memory_initialization=allow_initialization,
        mode=mode,
    )


def export_memory_artifacts(artifact_dir: str | Path, *, memory_config) -> dict[str, str]:
    """Bundle the validated frozen history encoder alongside GR00T deployment assets."""
    root = Path(artifact_dir)
    vision = root / "deployment/memory/vision.npz"
    vision.parent.mkdir(parents=True, exist_ok=True)
    staging = vision.with_name(f".{vision.name}.tmp")
    try:
        shutil.copyfile(memory_config.vision_checkpoint, staging)
        if content_sha256(staging) != memory_config.vision_sha256:
            raise ValueError("Fixed memory encoder changed during training.")
        staging.replace(vision)
    finally:
        staging.unlink(missing_ok=True)
    return {"memory_vision": vision.relative_to(root).as_posix()}
