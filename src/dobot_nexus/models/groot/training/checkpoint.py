"""Strict CPU materialization of native GR00T and Qwen3-VL deployment weights."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from itertools import chain
from pathlib import Path

import torch

from ..configuration_groot import _bool, _checkpoint_directory

_WRAPPERS = ("module.", "_fsdp_wrapped_module.", "_orig_mod.", "core_model.")
_DEPLOYMENT_WEIGHTS = ("deployment/pytorch/full_weights.pt", "full_weights.pt")
_LAYER = re.compile(r"backbone\.model\.(?:model\.)?language_model\.layers\.(\d+)\.")


def strip_prefixes(key: str) -> str:
    while key.startswith(_WRAPPERS):
        key = key.split(".", 1)[1]
    return key


def _weight_files(path):
    if path.is_file():
        _checkpoint_directory(path)  # Reject a single shard of an indexed checkpoint.
        return [path], None
    for name in (*_DEPLOYMENT_WEIGHTS, "model.safetensors"):
        if (path / name).is_file():
            return [path / name], None
    index = path / "model.safetensors.index.json"
    if index.is_file():
        weights = json.loads(index.read_text())["weight_map"]
        if not weights:
            raise ValueError(f"Empty safetensors index {index}")
        files = []
        for name in dict.fromkeys(weights.values()):
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(f"Invalid shard {name!r} in {index}")
            files.append(path / name)
        return files, weights
    raise FileNotFoundError(f"No GR00T .pt, safetensors weights or sharded index at {path}")


def _read_weights(files, index):
    for file in files:
        if file.suffix == ".pt":
            weights = torch.load(file, map_location="cpu", weights_only=True)
            while weights:
                key, tensor = weights.popitem()
                yield key, tensor, False
        else:
            try:
                from safetensors import safe_open
            except ImportError as exc:
                raise ImportError("Install safetensors to read GR00T or Qwen3-VL weights.") from exc
            with safe_open(file, framework="pt", device="cpu") as reader:
                if index and set(reader.keys()) != {k for k, v in index.items() if v == file.name}:
                    raise RuntimeError(f"Shard keys disagree with the safetensors index: {file}")
                for key in reader.keys():
                    yield key, reader.get_tensor(key), True


def _canonical_key(key, expected):
    key = strip_prefixes(key)
    if key.startswith(("model.visual.", "model.language_model.", "lm_head.")):
        key = "backbone.model." + key
    elif key.startswith(("visual.", "language_model.")):
        key = "backbone.model.model." + key
    for stem in ("visual.", "language_model."):
        short = "backbone.model." + stem
        long = "backbone.model.model." + stem
        if key.startswith(short) and (alternate := long + key[len(short) :]) in expected:
            return alternate
        if key.startswith(long) and (alternate := short + key[len(long) :]) in expected:
            return alternate
    return key


def _separate_overlapping_weights(state, aliases):
    # Flat FSDP checkpoints can share storage across disjoint parameter views. Only
    # overlapping, independently trainable weights need a private copy.
    storage_groups = defaultdict(list)
    for name, tensor in state.items():
        if name not in aliases and tensor.numel():
            storage_groups[tensor.untyped_storage().data_ptr()].append(name)
    for names in storage_groups.values():
        if len(names) < 2:
            continue
        spans = []
        for name in names:
            value = state[name]
            size = value.element_size()
            start = value.storage_offset() * size
            extent = sum(
                (n - 1) * stride for n, stride in zip(value.shape, value.stride(), strict=True)
            )
            spans.append((start, start + (extent + 1) * size, name))
        previous_end = 0
        for start, end, name in sorted(spans):
            if start < previous_end:
                state[name] = state[name].clone()
            else:
                previous_end = end


def is_memory_key(key: str) -> bool:
    stripped = strip_prefixes(key)
    return (
        stripped.startswith(("memory_encoder.", "action_head.memory_encoder."))
        or ".memory_modulation." in stripped
    )


def load_groot_checkpoint(
    core_model,
    checkpoint=None,
    *,
    backbone_path=None,
    select_layer=None,
    init_from_backbone_only=False,
    allow_memory_initialization=False,
    mode="train",
):
    init_from_backbone_only = _bool(init_from_backbone_only, "init_from_backbone_only")
    allow_memory_initialization = _bool(
        allow_memory_initialization, "allow_memory_initialization"
    )
    if init_from_backbone_only and mode != "train":
        raise ValueError("init_from_backbone_only is allowed only in train mode")
    if allow_memory_initialization and mode != "train":
        raise ValueError("allow_memory_initialization is allowed only in train mode")
    if init_from_backbone_only and not allow_memory_initialization and any(
        is_memory_key(k) for k in core_model.state_dict()
    ):
        raise ValueError(
            "Backbone-only initialization of GR00T Memory requires memory_initialization='base'"
        )
    if not checkpoint and not (init_from_backbone_only and backbone_path):
        raise ValueError("GR00T requires model.checkpoint or backbone-only training weights")
    expected = core_model.state_dict()
    state = {}
    if select_layer is None:
        select_layer = getattr(getattr(core_model, "config", None), "select_layer", -1)

    def load(path, *, backbone_only):
        files, index = _weight_files(path)
        for raw, tensor, from_safetensors in _read_weights(files, index):
            key = _canonical_key(raw, expected)
            layer = _LAYER.match(key)
            if key not in expected:
                if (
                    mode == "train"
                    and from_safetensors
                    and layer
                    and 0 < select_layer <= int(layer[1])
                ):
                    continue
                raise RuntimeError(f"Unexpected GR00T checkpoint key {raw!r} in {path}")
            if backbone_only and key.startswith("action_head."):
                continue
            if key in state:
                raise RuntimeError(f"Duplicate GR00T checkpoint key {key!r}")
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"Expected a checkpoint tensor for {key}")
            if expected[key].is_floating_point() != tensor.is_floating_point():
                raise RuntimeError(f"Invalid checkpoint dtype for {key}: {tensor.dtype}")
            if tensor.shape != expected[key].shape:
                raise RuntimeError(
                    f"{key} shape {tensor.shape} does not match {expected[key].shape}"
                )
            if tensor.is_floating_point() and not all(
                torch.isfinite(chunk).all() for chunk in tensor.reshape(-1).split(1 << 20)
            ):
                raise RuntimeError(f"Non-finite GR00T checkpoint tensor {key!r}")
            # Only safetensors need a copy to release their file-backed storage.
            state[key] = tensor.detach().clone() if from_safetensors else tensor.detach()
        return all(file.suffix == ".safetensors" for file in files)

    path = Path(checkpoint or backbone_path).expanduser()
    if init_from_backbone_only and backbone_path:
        # Explicit backbone initialization accepts a standalone backbone even when
        # the train template still contains its native-checkpoint placeholder.
        deployment = path.suffix == ".pt" or any(
            (path / name).is_file() for name in _DEPLOYMENT_WEIGHTS
        )
        if not deployment:
            path = Path(backbone_path).expanduser()
    native_weights = load(path, backbone_only=init_from_backbone_only)
    if native_weights and backbone_path and not any(key.startswith("backbone.") for key in state):
        config_file = _checkpoint_directory(path) / "config.json"
        if (
            config_file.is_file()
            and json.loads(config_file.read_text()).get("model_type", "").lower() == "gr00tn1d7"
        ):
            load(Path(backbone_path).expanduser(), backbone_only=True)

    if init_from_backbone_only:
        head = core_model.action_head
        if any(t.is_meta for t in chain(head.parameters(), head.buffers())):
            # Run each native constructor on CPU, including nonstandard category weights,
            # positional embeddings and diffusion buffers.
            with torch.device("cpu"):
                head = type(head)(head.config)
        state.update(
            {
                "action_head." + k: v
                for k, v in head.state_dict().items()
                if not is_memory_key("action_head." + k)
            }
        )

    # A safetensors writer may store just one name for a tied embedding / LM head.
    tied = defaultdict(list)
    for name, param in core_model.named_parameters(remove_duplicate=False):
        tied[id(param)].append(name)
    aliases = {name for names in tied.values() for name in names[1:]}
    for names in tied.values():
        if len(names) > 1:
            source = next((state[k] for k in names if k in state), None)
            if source is not None:
                for name in names:
                    if name in state and not torch.equal(source, state[name]):
                        raise RuntimeError(f"Tied GR00T weights disagree: {names}")
                    state[name] = source

    fresh_memory = {key for key in expected if is_memory_key(key)}
    missing_set = set(expected.keys()) - set(state.keys())
    if missing_set and allow_memory_initialization and fresh_memory and missing_set == fresh_memory:
        head = getattr(core_model, "action_head", None)
        modules = []
        if head is not None:
            if getattr(head, "memory_encoder", None) is not None:
                modules.append(head.memory_encoder)
            for block in getattr(getattr(head, "model", None), "transformer_blocks", ()):
                if getattr(block, "memory_modulation", None) is not None:
                    modules.append(block.memory_modulation)
        for module in modules:
            module.to_empty(device="cpu")
            module.reset_parameters()
        initialized = core_model.state_dict()
        state.update({key: initialized[key] for key in fresh_memory})

    missing = sorted(expected.keys() - state.keys())
    if missing:
        raise RuntimeError(f"Missing GR00T checkpoint keys: {', '.join(missing)}")
    _separate_overlapping_weights(state, aliases)
    core_model.load_state_dict(state, strict=True, assign=True)
    # assign=True may wrap tied storage in distinct Parameter objects.
    for names in tied.values():
        for alias in names[1:]:
            owner, attr = alias.rsplit(".", 1)
            setattr(core_model.get_submodule(owner), attr, core_model.get_parameter(names[0]))
    if any(t.is_meta for t in chain(core_model.parameters(), core_model.buffers())):
        raise RuntimeError("GR00T checkpoint left meta parameters or buffers")
    return path
