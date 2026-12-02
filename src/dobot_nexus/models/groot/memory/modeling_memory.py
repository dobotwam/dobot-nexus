"""Native GR00T-N1.7 FrameSample Memory policy module."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from ..configuration_groot import validate_artifact_data_overrides as _base_validate_overrides
from ..modeling_groot import GrootModel
from .checkpoint import export_memory_artifacts, load_memory_checkpoint
from .configuration import resolve_config
from .data import MemoryDataAdapter
from .torch import install_memory


def validate_memory_artifact_data_overrides(requested, trained):
    _base_validate_overrides(requested, trained)


class GrootMemoryModel(GrootModel):
    """FrameSample history modulation using the standard GR00T lifecycle and flow objective."""

    validate_artifact_data_overrides = staticmethod(validate_memory_artifact_data_overrides)

    def __init__(self, config, *, mode: str, core_model=None, processor=None):
        resolved, memory = resolve_config(config, mode=mode)
        self.memory_config = memory
        super().__init__(resolved, mode=mode, core_model=core_model, processor=processor)
        if memory.camera not in self.groot_config.camera_names:
            raise ValueError("memory.camera is not among the configured public cameras.")
        if mode == "train":
            self._publish_memory_config(config)

    def _configure_core(self) -> None:
        super()._configure_core()
        install_memory(self.core_model, self.groot_config.torch_dtype)

    def _load_core_checkpoint(self):
        initialization = self.root_config.model.get("memory_initialization", "base")
        if initialization not in {"base", "trained"}:
            raise ValueError("model.memory_initialization must be 'base' or 'trained'.")
        cfg = self.groot_config
        return load_memory_checkpoint(
            self.core_model,
            cfg.checkpoint,
            backbone_path=cfg.backbone_path,
            select_layer=cfg.select_layer,
            init_from_backbone_only=cfg.init_from_backbone_only,
            allow_initialization=self.mode == "train" and initialization == "base",
            mode=self.mode,
        )

    def _build_adapter(self, *, processor=None):
        return MemoryDataAdapter(
            self.groot_config,
            self.root_config,
            self.memory_config,
            processor=processor,
            mode=self.mode,
        )

    def _publish_memory_config(self, config) -> None:
        self._record_config(config)
        config.setdefault("model", {})["memory"] = asdict(self.memory_config)
        if self.root_config.model.get("memory_reference_sha256"):
            config["model"]["memory_reference_sha256"] = (
                self.root_config.model.memory_reference_sha256
            )

    def build_train_dataloader(self, config):
        loader = super().build_train_dataloader(config)
        self._publish_memory_config(config)
        return loader

    def artifact_metadata(self) -> dict:
        result = super().artifact_metadata()
        result["memory"] = asdict(self.memory_config)
        result["memory_reference_sha256"] = self.root_config.model.get("memory_reference_sha256")
        return result

    def export_deployment_artifacts(
        self, *, source_weights: Path, artifact_dir: Path
    ) -> dict[str, str]:
        files = super().export_deployment_artifacts(
            source_weights=source_weights, artifact_dir=artifact_dir
        )
        files.update(export_memory_artifacts(artifact_dir, memory_config=self.memory_config))
        return files
