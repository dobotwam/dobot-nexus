from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path

import torch

from dobot_nexus.core.artifacts import (
    artifact_weight_path,
    load_manifest,
    resolve_artifact,
)
from dobot_nexus.core.config import (
    Config,
    is_template_default,
    load_config,
    resolve_autocast,
    resolve_checkpoint_artifact,
    resolve_training_runtime,
)
from dobot_nexus.modules.rtc import TrainRTCConfig

from .torch_core.configuration import Gr00tN1d7CoreConfig

# NVIDIA Isaac-GR00T N1.7 projector assignments (Apache-2.0, see torch_core/NOTICE.md).
EMBODIMENT_TAG_TO_PROJECTOR_INDEX = {
    # Pretrained projectors.
    "oxe_droid_relative_eef_relative_joint": 24,
    "xdof_relative_eef_relative_joint": 27,
    "xdof_relative_eef_relative_joint_subtask": 27,
    "real_g1_relative_eef_relative_joints": 25,
    "real_r1_pro_sharpa_relative_eef": 26,
    "real_r1_pro_sharpa_relative_eef_human": 26,
    "real_r1_pro_sharpa_relative_eef_maxinsights": 26,
    "real_r1_pro_sharpa_relative_eef_mecka": 26,
    # Post-training projectors.
    "unitree_g1_full_body_with_waist_height_nav_cmd": 25,
    "simpler_env_google": 0,
    "simpler_env_widowx": 1,
    "libero_sim": 2,
    "new_embodiment": 10,
}


def _bool(value, field):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise ValueError(f"{field} must be true or false, got {value!r}")


def _dtype(name):
    types = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    if name not in types:
        raise ValueError(f"Unsupported GR00T precision {name!r}")
    return types[name]


def _read_config(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _checkpoint_directory(path):
    path = Path(path).expanduser()
    if path.is_file():
        if (
            re.search(r"-\d+-of-\d+\.safetensors$", path.name)
            and (path.parent / "model.safetensors.index.json").is_file()
        ):
            raise ValueError(
                f"{path.name} is one shard. Pass the checkpoint directory {path.parent}"
            )
        return path.parent
    return path


_OVERRIDE_HINT = "Set model.allow_artifact_codec_override=true for an intentional transfer"


def _inherit_model_field(model, key, trained, *, training=False, allow_override=False):
    requested = model.get(key)
    if requested is not None and not allow_override and requested != trained:
        if training:
            raise ValueError(f"model.{key} conflicts with the Artifact. {_OVERRIDE_HINT}")
        raise ValueError(f"Cannot override trained model.{key}={trained}")
    if requested is None or not training:
        model[key] = trained


def _inherit_training_codec(config, model, root):
    saved = load_config(root / "config_resolved.yaml", expected_task="train")
    if (root / "manifest.yaml").is_file():
        _validate_artifact_codec(saved, load_manifest(root)["model"])
    allow_override = model.get("allow_artifact_codec_override", False)
    trained_tag = saved.model.get("embodiment_tag", "new_embodiment").lower()
    tag = str(model.get("embodiment_tag", trained_tag)).lower()
    if tag != trained_tag and not allow_override:
        raise ValueError(f"model.embodiment_tag conflicts with the Artifact. {_OVERRIDE_HINT}")
    model["embodiment_tag"] = tag
    if tag == trained_tag:
        _inherit_model_field(
            model, "embodiment_id", saved.model.get("embodiment_id"),
            training=True, allow_override=allow_override,
        )
    for key in ("state_dim", "action_dim", "action_horizon", "image_size"):
        trained = saved.model.get(key, getattr(GrootConfig, key))
        if key == "image_size":
            trained = tuple(trained)
            if isinstance(model.get(key), list):
                model[key] = tuple(model[key])
        if not allow_override and is_template_default(config, "model", key):
            model[key] = trained
        else:
            _inherit_model_field(
                model, key, trained, training=True, allow_override=allow_override
            )
    if "formalize_language" in saved.model:
        model.setdefault("formalize_language", saved.model["formalize_language"])
    data = config.setdefault("data", {})
    if not allow_override and data.get("normalization") not in (
        None, saved.data.get("normalization", "quantile")
    ):
        raise ValueError(f"data.normalization conflicts with the Artifact. {_OVERRIDE_HINT}")
    trained = saved.data.get("transforms", {}).get("action", {"type": "absolute"})
    action = data.get("transforms", {}).get("action", {})
    if not isinstance(action, Mapping):
        raise ValueError("data.transforms.action must be a mapping")
    if not allow_override:
        if is_template_default(config, "data", "transforms", "action", "type"):
            action = {key: value for key, value in action.items() if key != "type"}
        try:
            _validate_action_override(action, trained)
        except ValueError as exc:
            raise ValueError(f"{exc}. {_OVERRIDE_HINT}") from exc
    trained_type = trained.get("type", "absolute").lower()
    if str(action.get("type", trained_type)).lower() == trained_type:
        action = {**trained, **action}
    for key in ("normalization", "mask_episode_padding"):
        if data.get(key) is None and key in saved.data:
            data[key] = saved.data[key]
    data.setdefault("transforms", Config())["action"] = Config(action)


def _checkpoint_configs(config, model, mode):
    checkpoint = model.get("checkpoint")
    backbone_path = model.get("backbone_path")
    backbone_dir = _checkpoint_directory(backbone_path) if backbone_path else None
    core, backbone_config = {}, model.get("backbone_config")
    if checkpoint:
        artifact_root = resolve_checkpoint_artifact(checkpoint)
        root = artifact_root if artifact_root is not None else _checkpoint_directory(checkpoint)
        deployment = root / "deployment"
        path = root / "config.json"
        if (deployment / "groot_config.json").is_file():
            if mode == "train":
                _inherit_training_codec(config, model, root)
            core = _read_config(deployment / "groot_config.json")
            backbone_config = _read_config(deployment / "backbone_config.json")
            if not model.get("processor_path"):
                model["processor_path"] = str(deployment / "processor")
            return core, backbone_config
        if path.is_file():
            payload = _read_config(path)
            if payload.get("model_type") == "qwen3_vl":
                backbone_config = payload
            elif payload.get("model_type", "Gr00tN1d7").lower() == "gr00tn1d7":
                core = payload
                backbone_config = core.get("backbone_config", backbone_config)
            else:
                raise ValueError(f"Unsupported model_type in {path}")
    if backbone_dir is not None:
        path = backbone_dir / "config.json"
        if path.is_file():
            backbone_config = _read_config(path)
    if model.get("init_from_backbone_only") and backbone_config is not None:
        width = backbone_config["text_config"]["hidden_size"]
        if model.get("backbone_embedding_dim", width) != width:
            raise ValueError(f"model.backbone_embedding_dim must match Qwen hidden_size={width}")
        core["backbone_embedding_dim"] = width
    return core, backbone_config


def validate_artifact_data_overrides(requested, trained):
    """Check explicit inference codec settings before restoring the training data config."""
    if "normalization" in requested and requested["normalization"] != trained.get(
        "normalization", "quantile"
    ):
        raise ValueError("Cannot override trained data.normalization")
    mapping = requested.get("field_mapping", {})
    if "images" in mapping:
        images = mapping["images"]
        trained_images = trained.get("field_mapping", {}).get("images", {})
        if (
            not isinstance(images, Mapping)
            or not isinstance(trained_images, Mapping)
            or list(images.items()) != list(trained_images.items())
        ):
            raise ValueError("Cannot override trained data.field_mapping.images or camera order")
    _validate_action_override(
        requested.get("transforms", {}).get("action", {}),
        trained.get("transforms", {}).get("action", {}),
    )


def _validate_action_override(action, trained_action):
    if not isinstance(action, Mapping):
        raise ValueError("data.transforms.action must be a mapping")
    if (
        "type" in action
        and str(action["type"]).lower() != trained_action.get("type", "absolute").lower()
    ):
        raise ValueError("Cannot override trained data.transforms.action.type")
    if "delta_mask" in action and action["delta_mask"] != trained_action.get("delta_mask"):
        raise ValueError("Cannot override trained data.transforms.action.delta_mask")


def _normalize_attention_configs(model):
    flags = {
        "interleave_self_attention",
        "attention_bias",
        "upcast_attention",
        "norm_elementwise_affine",
        "final_dropout",
        "ff_bias",
        "attention_out_bias",
    }
    for section in ("diffusion_model_cfg", "vl_self_attention_cfg"):
        if model.get(section) is not None:
            if not isinstance(model[section], Mapping):
                raise ValueError(f"model.{section} must be a mapping")
            options = dict(model[section])
            for key in flags & options.keys():
                options[key] = _bool(options[key], f"model.{section}.{key}")
            model[section] = options


def _validate_artifact_codec(saved, metadata):
    if metadata.get("normalization") != saved.data.get("normalization", "quantile"):
        raise ValueError("Artifact normalization disagrees with its saved configuration")
    images = saved.data.get("field_mapping", {}).get("images")
    if not isinstance(images, Mapping) or metadata.get("camera_names") != list(images):
        raise ValueError("Artifact camera_names disagree with the saved data.field_mapping.images")
    if saved.model.get("camera_names", list(images)) != list(images):
        raise ValueError("Artifact model.camera_names disagree with the saved camera order")
    for key in (
        "max_state_dim", "max_action_dim", "select_layer", "backbone_embedding_dim",
        "embodiment_id", "embodiment_tag", "state_dim", "action_dim", "action_horizon",
    ):
        if metadata.get(key) != saved.model.get(key):
            raise ValueError(f"Artifact {key} disagrees with its saved configuration")
    for key, default in (
        ("image_size", [256, 256]), ("formalize_language", False), ("state_history_length", 1)
    ):
        trained = saved.model.get(key, default)
        if key == "formalize_language":
            trained = _bool(trained, "model.formalize_language")
        if metadata.get(key, trained) != trained:
            raise ValueError(f"Artifact {key} disagrees with its saved configuration")


def _artifact_configs(config, model):
    root = resolve_artifact(model["artifact"])
    deployment = root / "deployment"
    saved = load_config(root / "config_resolved.yaml", expected_task="train")
    manifest = load_manifest(root)
    _validate_artifact_codec(saved, manifest["model"])
    validate_artifact_data_overrides(config.get("data", {}), saved.data)
    for key, default in (("image_size", [256, 256]), ("formalize_language", False)):
        trained = saved.model.get(key, default)
        if key == "formalize_language":
            trained = _bool(trained, "model.formalize_language")
        if key in model and model[key] != trained:
            raise ValueError(f"Cannot override trained model.{key}")
        model[key] = trained
    core = _read_config(deployment / "groot_config.json")
    _normalize_attention_configs(core)
    backbone_path = deployment / "backbone_config.json"
    backbone_config = _read_config(backbone_path) if backbone_path.is_file() else None
    for key in (
        "max_state_dim", "max_action_dim", "select_layer", "embodiment_id", "backbone_embedding_dim"
    ):
        trained = saved.model[key]
        if core.get(key, trained) != trained:
            raise ValueError(f"Artifact {key} disagrees with its saved configuration")
        _inherit_model_field(model, key, trained)
    for key in (
        "embodiment_tag", "state_dim", "action_dim", "action_horizon", "state_history_length"
    ):
        if key in saved.model:
            _inherit_model_field(model, key, saved.model[key])
    for key in model.keys() & core.keys():
        if model[key] != core[key]:
            raise ValueError(f"Cannot override trained model.{key}")
    model["artifact"] = str(root)
    model.setdefault("attention_backend", saved.model.get("attention_backend", "sdpa"))
    data = saved.data
    data.norm_stats_path = str(root / manifest["files"]["norm_stats"])
    config["data"] = data
    checkpoint = str(artifact_weight_path(root))
    model.update(backbone_path=None, checkpoint=checkpoint)
    return core, backbone_config


@dataclass(frozen=True)
class GrootConfig(Gr00tN1d7CoreConfig):
    checkpoint: str | None = None
    backbone_path: str | None = None
    processor_path: str | None = None
    artifact: str | None = None
    init_from_backbone_only: bool = False
    allow_artifact_codec_override: bool = False
    embodiment_tag: str = "new_embodiment"
    embodiment_id: int = 10
    state_dim: int = 14
    action_dim: int = 14
    precision: str = "bf16"
    parameter_precision: str = "fp32"
    autocast: str = "auto"
    attention_backend: str = "sdpa"
    num_steps: int = 4
    image_size: tuple[int, int] = (256, 256)
    camera_mapping: dict = field(default_factory=dict)
    formalize_language: bool = False
    local_files_only: bool = True
    backbone_config: dict | None = None

    @property
    def camera_names(self):
        return tuple(self.camera_mapping)

    @property
    def torch_dtype(self):
        return _dtype(self.precision)

    @property
    def parameter_torch_dtype(self):
        return _dtype(self.parameter_precision)

    @classmethod
    def from_config(cls, config, *, mode: str) -> GrootConfig:
        if mode not in {"train", "infer"}:
            raise ValueError(f"GR00T mode must be train or infer, got {mode!r}")
        model = config["model"]
        if TrainRTCConfig.from_mapping(model.get("rtc")).enabled:
            raise ValueError(
                "GR00T does not support training-time model.rtc; "
                "configure runtime RTC blending via inference.rtc instead."
            )
        model.pop("rtc", None)
        model = dict(model)
        for key in ("embodiment_tag", "formalize_language"):
            if model.get(key) is None:
                model.pop(key, None)
        _normalize_attention_configs(model)
        boolean_fields = {f.name for f in fields(cls) if isinstance(f.default, bool)}
        for key in model.keys() & boolean_fields:
            model[key] = _bool(model[key], f"model.{key}")
        if mode == "infer" and model.get("init_from_backbone_only"):
            raise ValueError("model.init_from_backbone_only is only available during training.")
        if model.get("backbone_path") in ("null", ""):
            model["backbone_path"] = None
        if mode == "infer" and model.get("artifact"):
            core, backbone_config = _artifact_configs(config, model)
        else:
            core, backbone_config = _checkpoint_configs(config, model, mode)
            _normalize_attention_configs(core)
        data = config.get("data", {})
        # Runtime tuning defaults belong to Nexus; architecture defaults come from the checkpoint.
        values = {f.name: core[f.name] for f in fields(Gr00tN1d7CoreConfig) if f.name in core}
        if "formalize_language" in core:
            values["formalize_language"] = core["formalize_language"]
        if mode == "train":
            for key in (
                "state_dropout_prob",
                "tune_llm",
                "tune_visual",
                "tune_top_llm_layers",
                "tune_projector",
                "tune_diffusion_model",
                "tune_vlln",
            ):
                values.pop(key, None)
        values.update({f.name: model[f.name] for f in fields(cls) if model.get(f.name) is not None})
        for key in values.keys() & boolean_fields:
            values[key] = _bool(values[key], f"model.{key}")
        tag = str(model.get("embodiment_tag", "new_embodiment")).lower()
        index = model.get("embodiment_id")
        if index is None:
            if tag not in EMBODIMENT_TAG_TO_PROJECTOR_INDEX:
                raise ValueError(
                    f"Unknown model.embodiment_tag {tag!r}; supply model.embodiment_id"
                )
            index = EMBODIMENT_TAG_TO_PROJECTOR_INDEX[tag]
        cameras = data.get("field_mapping", {}).get("images")
        if not isinstance(cameras, Mapping) or not cameras or not all(
            isinstance(name, str) and name for pair in cameras.items() for name in pair
        ):
            raise ValueError("data.field_mapping.images must map public names to dataset features")
        camera_names = model.get("camera_names")
        if "camera_names" in model and (
            not isinstance(camera_names, (list, tuple)) or list(camera_names) != list(cameras)
        ):
            raise ValueError("model.camera_names must match data.field_mapping.images in order")
        runtime = config.get("runtime", {})
        precision = model.get("precision", runtime.get("precision", "bf16"))
        values.update(
            backbone_config=backbone_config,
            embodiment_tag=tag,
            embodiment_id=index,
            image_size=tuple(model.get("image_size", (256, 256))),
            camera_mapping=dict(cameras),
            autocast=resolve_autocast(config),
            precision=precision,
            parameter_precision=model.get("parameter_precision", "fp32")
            if mode == "train"
            else model.get("inference_parameter_precision", precision),
            num_steps=(config.get("inference", {}) if mode == "infer" else {}).get(
                "num_steps", model.get("num_steps", 4)
            ),
        )
        result = cls(**values)
        result.validate()
        if mode == "train":
            if result.parameter_torch_dtype != torch.float32:
                raise ValueError("GR00T training requires model.parameter_precision=fp32")
            if _dtype(runtime.get("precision", precision)) != result.torch_dtype:
                raise ValueError("model.precision and runtime.precision must match")
            fsdp = runtime.get("fsdp", {})
            enabled = fsdp.get("enabled", False)
            if enabled == "auto":
                enabled = resolve_training_runtime(config).fsdp.enabled
            if enabled is True and _dtype(fsdp.get("param_dtype", precision)) != result.torch_dtype:
                raise ValueError("runtime.fsdp.param_dtype and model.precision must match")
        return result

    def validate(self):
        _ = self.torch_dtype, self.parameter_torch_dtype
        for key in (
            "max_state_dim", "max_action_dim", "state_dim", "action_dim",
            "action_horizon", "state_history_length", "backbone_embedding_dim",
            "hidden_size", "input_embedding_dim", "max_num_embodiments", "num_steps",
            "attend_text_every_n_blocks", "max_seq_len", "num_timestep_buckets",
        ):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"model.{key} must be a positive integer, got {value!r}")
        if self.state_history_length != 1:
            raise ValueError("GR00T observations require state_history_length=1")
        if type(self.select_layer) is not int:
            raise ValueError("model.select_layer must be an integer")
        if type(self.tune_top_llm_layers) is not int or self.tune_top_llm_layers < 0:
            raise ValueError("model.tune_top_llm_layers must be a non-negative integer")
        if self.input_embedding_dim % 2:
            raise ValueError("model.input_embedding_dim must be even for sinusoidal time encoding")
        if self.add_pos_embed and self.action_horizon > self.max_seq_len:
            raise ValueError("model.action_horizon exceeds model.max_seq_len")
        if not (self.noise_beta_alpha > 0 and self.noise_beta_beta > 0 and 0 < self.noise_s < 1):
            raise ValueError("GR00T requires positive Beta concentrations and 0 < noise_s < 1")
        if self.state_dim > self.max_state_dim or self.action_dim > self.max_action_dim:
            raise ValueError("state_dim and action_dim must fit max_state_dim and max_action_dim")
        if (
            type(self.embodiment_id) is not int
            or not 0 <= self.embodiment_id < self.max_num_embodiments
        ):
            raise ValueError(f"model.embodiment_id must be in [0, {self.max_num_embodiments})")
        if len(self.image_size) != 2 or any(type(x) is not int or x <= 0 for x in self.image_size):
            raise ValueError("model.image_size requires positive integer height and width")
        if self.attention_backend not in {"sdpa", "flash_attention_2", "eager"}:
            raise ValueError(f"Unsupported model.attention_backend={self.attention_backend!r}")
        if not 0 <= self.state_dropout_prob <= 1:
            raise ValueError("model.state_dropout_prob must be in [0, 1]")
