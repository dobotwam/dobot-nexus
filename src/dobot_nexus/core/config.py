from __future__ import annotations

import ast
import copy
import os
import re
from collections.abc import Mapping
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml

_ENV_PATTERN = re.compile(r"\$\{env:([A-Za-z_][A-Za-z0-9_]*)(?:,([^}]*))?\}")
_PACKAGE_DIR = Path(__file__).resolve().parents[1]
_PACKAGED_GROOT_TRAIN_TEMPLATE = _PACKAGE_DIR / "models/groot/templates/train.yaml"
_CHECKOUT_GROOT_TRAIN_TEMPLATE = (
    (_PACKAGE_DIR.parents[1] / "examples/configs/train/groot.yaml").resolve()
    if _PACKAGE_DIR.parent.name == "src" else None
)
_GROOT_STOCK_DEFAULTS = {
    "model": {"state_dim": 14, "action_dim": 14, "action_horizon": 40, "image_size": [256, 256]},
    "data": {"transforms": {"action": {"type": "absolute"}}},
}


class Config(dict):
    """A mapping with attribute access and per-field stock template origins."""

    @cached_property
    def _template_keys(self) -> set[str]:
        return set()

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setitem__(self, key, value):
        # Python writes the same child back after cfg.section |= overrides.
        if isinstance(value, Mapping) and value is self.get(key):
            return
        super().__setitem__(key, value)
        self._template_keys.discard(key)

    __setattr__ = __setitem__

    def update(self, *args, **kwargs):
        values = dict(*args, **kwargs)
        super().update(values)
        self._template_keys.difference_update(values)

    def __ior__(self, other):
        self.update(other)
        return self

    def __or__(self, other):
        if not isinstance(other, Mapping):
            return NotImplemented
        result = Config({**self, **other})
        result._template_keys.update(self._template_keys.difference(other))
        if isinstance(other, Config):
            result._template_keys.update(other._template_keys.difference(self))
        return result

    def __ror__(self, other):
        if not isinstance(other, Mapping):
            return NotImplemented
        return Config(other) | self

    def copy(self):
        return self | {}

    def __deepcopy__(self, memo):
        result = type(self)()
        memo[id(self)] = result
        for key, value in self.items():
            result[copy.deepcopy(key, memo)] = copy.deepcopy(value, memo)
        result._template_keys.update(self._template_keys)
        return result

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def get_path(self, path: str, default: Any = None) -> Any:
        value: Any = self
        for part in path.split("."):
            if not isinstance(value, Mapping) or part not in value:
                return default
            value = value[part]
        return value


def is_template_default(mapping: Mapping, key: str, *nested: str) -> bool:
    """Whether a field still carries its stock training-template value."""
    for part in (key, *nested):
        if not isinstance(mapping, Config) or part not in mapping._template_keys:
            return False
        mapping = mapping.get(part)
    # The image size is mutable. Check its contents as well as its origin.
    if part == "image_size":
        return mapping == _GROOT_STOCK_DEFAULTS["model"]["image_size"]
    return mapping is not None and not isinstance(mapping, Mapping)


def _mark_stock_defaults(node: Config, defaults: Mapping) -> None:
    for key, stock in defaults.items():
        value = node.get(key)
        if isinstance(stock, dict) and isinstance(value, Config):
            _mark_stock_defaults(value, stock)
        elif value != stock:
            continue
        node._template_keys.add(key)


def _wrap(value: Any, *, clone: bool = False) -> Any:
    if isinstance(value, Mapping):
        result = Config({str(key): _wrap(item, clone=clone) for key, item in value.items()})
        if clone and isinstance(value, Config):
            result._template_keys.update(value._template_keys)
        return result
    if isinstance(value, (list, tuple)):
        items = [_wrap(item, clone=clone) for item in value]
        return tuple(items) if isinstance(value, tuple) and not clone else items
    if clone:
        return str(value) if isinstance(value, Path) else copy.deepcopy(value)
    return value


def to_plain_dict(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): to_plain_dict(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_plain_dict(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _env_value(match: re.Match[str]) -> str:
    name, default = match.groups()
    resolved = os.getenv(name, default)
    if resolved is None:
        raise ValueError(f"Environment variable {name!r} is required.")
    return resolved


def resolve_environment(value: Any) -> Any:
    if isinstance(value, Mapping):
        resolved = {key: resolve_environment(item) for key, item in value.items()}
        if isinstance(value, Config):
            resolved = Config(resolved)
            resolved._template_keys.update(value._template_keys)
        return resolved
    if isinstance(value, list):
        return [resolve_environment(item) for item in value]
    if isinstance(value, str):
        return _ENV_PATTERN.sub(_env_value, value)
    return value


def parse_override(value: str) -> Any:
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none"}:
        return None
    try:
        return ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return value


def apply_overrides(config: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got {item!r}.")
        key, raw_value = item.split("=", 1)
        if not key:
            raise ValueError(f"Override has an empty key: {item!r}.")
        target = config
        parts = key.split(".")
        for part in parts[:-1]:
            child = target.get(part)
            if child is None:
                target[part] = Config() if isinstance(target, Config) else {}
                child = target[part]
            if not isinstance(child, dict):
                raise ValueError(f"Override path {key!r} crosses non-mapping field {part!r}.")
            target = child
        value = parse_override(raw_value)
        target[parts[-1]] = _wrap(value) if isinstance(target, Config) else value
    return config


def resolve_autocast(config: Mapping[str, Any]) -> str:
    """Resolve the outer autocast policy without importing a model or Torch."""
    runtime = config.get("runtime", {})
    if not isinstance(runtime, Mapping):
        raise ValueError("runtime must be a mapping.")
    value = runtime.get("autocast", "auto")
    # PyYAML reads an unquoted `off` as False; CLI overrides retain the string.
    if value is False:
        return "off"
    if isinstance(value, str) and value.lower() in {"auto", "off"}:
        return value.lower()
    raise ValueError("runtime.autocast must be 'auto' or 'off'.")


def resolve_checkpoint_artifact(checkpoint: Any) -> Path | None:
    from .artifacts import resolve_checkpoint_artifact as resolve

    return resolve(checkpoint)


def validate_config(config: Mapping[str, Any], expected_task: str | None = None) -> None:
    resolve_autocast(config)
    schema_version = config.get("schema_version")
    if schema_version != 1:
        raise ValueError(f"schema_version must be 1, got {schema_version!r}.")
    task = config.get("task")
    if task not in {"train", "infer"}:
        raise ValueError(f"task must be 'train' or 'infer', got {task!r}.")
    if expected_task is not None and task != expected_task:
        raise ValueError(f"Expected task={expected_task!r}, got {task!r}.")
    algorithm_target(config)
    model = config.get("model")
    if not isinstance(model, Mapping):
        raise ValueError("model must be a mapping.")
    target = model.get("target")
    if not isinstance(target, str) or ":" not in target:
        raise ValueError("model.target must use the 'module:object' form.")
    for key in ("state_dim", "action_dim", "action_horizon"):
        value = model.get(key)
        if value is None and (
            (task == "infer" and model.get("artifact"))
            or (task == "train" and resolve_checkpoint_artifact(model.get("checkpoint")))
        ):
            continue  # The Artifact supplies the public dimensions.
        if type(value) is not int or value <= 0:
            raise ValueError(f"model.{key} must be a positive integer, got {value!r}.")
    if task == "train":
        train = config.get("train")
        if not isinstance(train, Mapping):
            raise ValueError("train configuration is required for task='train'.")
        if not isinstance(config.get("data"), Mapping):
            raise ValueError("data configuration is required for task='train'.")
        resume_limit = train.get("resume_limit", 2)
        if resume_limit is not None and (
            not isinstance(resume_limit, int)
            or isinstance(resume_limit, bool)
            or resume_limit < 0
        ):
            raise ValueError("train.resume_limit must be null or a non-negative integer.")
        resume_from = train.get("resume_from")
        if resume_from is not None and not isinstance(resume_from, (str, Path)):
            raise ValueError("train.resume_from must be null, 'auto', or a checkpoint path.")
    if task == "infer" and not model.get("artifact") and not model.get("checkpoint"):
        raise ValueError("Inference requires model.artifact or model.checkpoint.")


def algorithm_target(config: Mapping[str, Any]) -> str | None:
    """Resolve trainer selection without importing training dependencies."""
    algorithm = config.get("algorithm", "bc")
    if isinstance(algorithm, str) and algorithm == "bc":
        return None
    if not isinstance(algorithm, Mapping):
        raise ValueError("algorithm must be 'bc' or a mapping containing target.")
    target = algorithm.get("target")
    if not isinstance(target, str) or not re.fullmatch(
        r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", target
    ):
        raise ValueError("algorithm.target must use module:object.")
    return target


def _merge_config(base: Config, overlay: dict[str, Any]) -> Config:
    """Apply an explicit recipe to the freshly read base, preserving untouched sibling fields."""
    for raw_key, value in overlay.items():
        key = str(raw_key)
        if isinstance(value, dict) and isinstance(base.get(key), Config):
            _merge_config(base[key], value)
        else:
            base[key] = _wrap(value)
    return base


def _is_groot_stock_template(path: Path, content: bytes) -> bool:
    if path in (_PACKAGED_GROOT_TRAIN_TEMPLATE, _CHECKOUT_GROOT_TRAIN_TEMPLATE):
        return True
    if path.parts[-4:] != ("examples", "configs", "train", "groot.yaml"):
        return False
    return content == _PACKAGED_GROOT_TRAIN_TEMPLATE.read_bytes()


def _read_config(
    path: Path, parents: tuple[Path, ...] = (), *, allow_extends: bool = True,
    raw_bytes: bytes | None = None,
) -> Config:
    if path in parents:
        chain = " -> ".join(str(item) for item in (*parents, path))
        raise ValueError(f"Circular config extends: {chain}")
    if len(parents) >= 32:
        raise ValueError(f"Config extends exceeds 32 levels: {path}")
    if raw_bytes is None:
        if not path.is_file():
            raise FileNotFoundError(f"Config not found: {path}")
        raw_bytes = path.read_bytes()
    payload = yaml.safe_load(raw_bytes.decode("utf-8"))
    if payload is None:
        payload = {}
    if not isinstance(payload, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    if "extends" not in payload:
        config = _wrap(payload)
        if _is_groot_stock_template(path, raw_bytes):
            _mark_stock_defaults(config, _GROOT_STOCK_DEFAULTS)
        return config
    if not allow_extends:
        raise ValueError(f"Resolved config cannot use extends: {path}")
    base = payload.pop("extends")
    if not isinstance(base, str) or not base.strip():
        raise ValueError(f"Config extends must name one YAML file: {path}")
    base_path = (path.parent / Path(base).expanduser()).resolve()
    return _merge_config(_read_config(base_path, (*parents, path)), payload)


def _finish_config(config, config_path, overrides, expected_task):
    apply_overrides(config, overrides)
    if "extends" in config:
        raise ValueError("Declare extends in the YAML file, not as a command-line override.")
    validate_config(config, expected_task=expected_task)
    config.setdefault("exp", Config())
    config.exp.setdefault("config_path", str(config_path))
    return config


def load_config_bytes(
    raw_bytes: bytes, path: str | Path, *, expected_task: str | None = None,
    allow_extends: bool = True,
) -> Config:
    """Load captured YAML bytes, resolving any permitted base relative to path."""
    config_path = Path(path).expanduser().resolve()
    payload = _read_config(config_path, raw_bytes=raw_bytes, allow_extends=allow_extends)
    return _finish_config(resolve_environment(payload), config_path, None, expected_task)


def load_config(
    path: str | Path,
    overrides: list[str] | None = None,
    *,
    expected_task: str | None = None,
    allow_extends: bool = True,
) -> Config:
    """Load a YAML template or recipe, then apply environment and CLI overrides.

    For training, ``groot`` selects the packaged template if no such local path exists.
    ``extends`` names one base file relative to the declaring YAML. It is removed
    during loading, so saved resolved configs do not depend on template files.
    """
    source = Path(path).expanduser()
    if source.name == "config_resolved.yaml":
        from dobot_nexus.core.artifacts import get_verified_artifact_snapshot

        snapshot = get_verified_artifact_snapshot(source.parent, resolve_pointer=False)
        if snapshot is not None:
            # Model constructors may request the training config again. Its environment
            # values were already resolved when the verified bytes were parsed.
            return _finish_config(clone_config(snapshot[1]), source, overrides, expected_task)
    config_path = source.resolve()
    if expected_task == "train" and str(path) == "groot" and not config_path.exists():
        config_path = _PACKAGED_GROOT_TRAIN_TEMPLATE
    payload = _read_config(config_path, allow_extends=allow_extends)
    return _finish_config(resolve_environment(payload), config_path, overrides, expected_task)


def clone_config(config: Mapping[str, Any]) -> Config:
    return _wrap(config, clone=True)


def resolve_training_runtime(config: Mapping[str, Any], *, world_size: int | None = None) -> Config:
    """Resolve auto launch settings without importing Torch or mutating the input.

    The launcher supplies its planned process count and workers read torchrun's WORLD_SIZE.
    """
    resolve_autocast(config)
    if world_size is None:
        try:
            world_size = int(os.environ.get("WORLD_SIZE", "1"))
        except ValueError as exc:
            raise ValueError("WORLD_SIZE must be a positive integer.") from exc
    if type(world_size) is not int or world_size <= 0:
        raise ValueError("world_size must be a positive integer.")
    runtime = clone_config(config.get("runtime", {}))
    launcher = str(runtime.get("launcher", "local")).lower()
    if launcher not in {"auto", "local", "accelerate"}:
        raise ValueError(f"Unsupported runtime.launcher={launcher!r}.")
    fsdp = runtime.get("fsdp", {})
    enabled = fsdp.get("enabled", False)
    if type(enabled) is not bool and enabled != "auto":
        raise ValueError("runtime.fsdp.enabled must be true, false, or 'auto'.")
    if launcher == "auto":
        launcher = "local" if world_size == 1 else "accelerate"
        runtime["launcher"] = launcher
    if enabled == "auto":
        enabled = launcher == "accelerate" and world_size > 1
        fsdp["enabled"] = enabled
    if launcher == "local" and world_size != 1:
        raise ValueError("runtime.launcher=local requires exactly one process.")
    if enabled and world_size < 2:
        raise ValueError("Config enables FSDP and requires at least two processes.")
    return runtime


def save_config(config: Mapping[str, Any], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(to_plain_dict(config), handle, sort_keys=False, allow_unicode=True)
