# Copyright 2026 The RLinf Authors & Dobot Nexus Contributors.
# SPDX-License-Identifier: Apache-2.0
"""Self-contained frozen SigLIP history encoder for GR00T FrameSample v1 stores."""

from __future__ import annotations

import hashlib
import io
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..torch_core.attention import configure_cuda_sdpa_for_groot
from .feature_store import content_sha256

_SIGLIP_VARIANTS = {
    "mu": {"width": 32, "depth": 1, "mlp_dim": 128, "num_heads": 2},
    "So400m": {"width": 1152, "depth": 27, "mlp_dim": 4304, "num_heads": 16},
}


def _decode_siglip_variant(variant: str) -> dict:
    name, patch = variant, (16, 16)
    if "/" in variant:
        name, raw_patch = variant.split("/", 1)
        size = int(raw_patch)
        patch = (size, size)
    if name not in _SIGLIP_VARIANTS:
        raise ValueError(f"Unsupported frozen SigLIP variant {variant!r}.")
    return {**_SIGLIP_VARIANTS[name], "patch_size": patch}


def resize_with_pad_torch(
    images: torch.Tensor,
    height: int,
    width: int,
    mode: str = "bilinear",
    *,
    antialias: bool = False,
) -> torch.Tensor:
    """Aspect-preserving float resize with -1.0 black padding matching FrameSample v1."""
    squeeze_batch = images.dim() == 3
    if squeeze_batch:
        images = images.unsqueeze(0)
    images = images.permute(0, 3, 1, 2)
    _, _, cur_h, cur_w = images.shape
    ratio = max(cur_w / width, cur_h / height)
    resized_h = int(cur_h / ratio)
    resized_w = int(cur_w / ratio)
    resized = F.interpolate(
        images,
        size=(resized_h, resized_w),
        mode=mode,
        align_corners=False,
        antialias=antialias,
    )
    if images.dtype == torch.uint8:
        resized = torch.round(resized).clamp(0, 255).to(torch.uint8)
    elif images.dtype in (torch.float32, torch.float16, torch.bfloat16):
        resized = resized.clamp(-1.0, 1.0)
    pad_h0, rem_h = divmod(height - resized_h, 2)
    pad_w0, rem_w = divmod(width - resized_w, 2)
    fill_val = 0 if images.dtype == torch.uint8 else -1.0
    padded = F.pad(
        resized,
        (pad_w0, pad_w0 + rem_w, pad_h0, pad_h0 + rem_h),
        mode="constant",
        value=fill_val,
    ).permute(0, 2, 3, 1)
    return padded.squeeze(0) if squeeze_batch else padded


class _SiglipMlp(nn.Module):
    def __init__(self, dim: int, mlp_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, dim)
        self.gelu_approximate = "tanh"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate=self.gelu_approximate))


class _SiglipLayerNorm(nn.LayerNorm):
    """FP32 statistics/affine parameters with BF16 output activations."""

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = value.float()
        mean = value.mean(dim=-1, keepdim=True)
        variance = (value.square().mean(dim=-1, keepdim=True) - mean.square()).clamp_min(0)
        scale = torch.rsqrt(variance + self.eps) * self.weight.float()
        return ((value - mean) * scale + self.bias.float()).to(torch.bfloat16)


class _SiglipBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_dim: int) -> None:
        super().__init__()
        self.norm1 = _SiglipLayerNorm(dim, eps=1e-6)
        self.norm2 = _SiglipLayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=0.0, batch_first=True)
        self.mlp = _SiglipMlp(dim, mlp_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_dtype = self.norm1.weight.dtype
        y = self.norm1(x.to(norm_dtype))
        # Match Pi0.5/Linen frozen SigLIP arithmetic (default need_weights=True avoids SDPA drift).
        y, _ = self.attn(y, y, y)
        x = x + y
        y = self.norm2(x.to(norm_dtype))
        return x + self.mlp(y)


class _SiglipEncoder(nn.Module):
    def __init__(self, dim: int, depth: int, num_heads: int, mlp_dim: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_SiglipBlock(dim, num_heads, mlp_dim) for _ in range(depth)]
        )
        self.norm = _SiglipLayerNorm(dim, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm(x.to(self.norm.weight.dtype))


class SigLIPViT(nn.Module):
    """Frozen SigLIP vision transformer aligned with FrameSample v1 feature stores."""

    def __init__(self, variant: str = "So400m/14", num_classes: int = 2048) -> None:
        super().__init__()
        params = _decode_siglip_variant(variant)
        self.width = params["width"]
        self.depth = params["depth"]
        self.num_heads = params["num_heads"]
        self.mlp_dim = params["mlp_dim"]
        self.patch_size = params["patch_size"]
        self.dtype_mm = torch.bfloat16
        self.stem = nn.Conv2d(
            3, self.width, kernel_size=self.patch_size, stride=self.patch_size, padding=0, bias=True
        )
        num_patches = (224 // self.patch_size[0]) * (224 // self.patch_size[1])
        self.pos_embedding = nn.Parameter(torch.zeros(1, num_patches, self.width))
        self.encoder = _SiglipEncoder(self.width, self.depth, self.num_heads, self.mlp_dim)
        self.head = nn.Linear(self.width, num_classes)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, None]:
        x = image.permute(0, 3, 1, 2).float()
        x = F.conv2d(
            x,
            self.stem.weight.float(),
            self.stem.bias.float() if self.stem.bias is not None else None,
            stride=self.stem.stride,
            padding=self.stem.padding,
        )
        b, c, h, w = x.shape
        x = x.reshape(b, c, h * w).permute(0, 2, 1) + self.pos_embedding.float()
        x = self.encoder(x.to(self.dtype_mm))
        return self.head(x), None


def configure_frozen_siglip(model: SigLIPViT) -> None:
    model.dtype_mm = torch.bfloat16
    for block in model.encoder.layers:
        block.attn.to(dtype=torch.bfloat16)
        block.mlp.to(dtype=torch.bfloat16)
        block.mlp.gelu_approximate = "tanh"
    model.head.to(dtype=torch.bfloat16)


def pool_siglip_tokens(tokens: torch.Tensor) -> torch.Tensor:
    """Pool 16x16 patches in 4x4 windows with spatial-order BF16 accumulation."""
    batch, _, channels = tokens.shape
    grid = tokens.reshape(batch, 4, 4, 4, 4, channels)
    pooled = torch.zeros_like(grid[:, :, 0, :, 0])
    for row in range(4):
        for column in range(4):
            pooled = pooled + grid[:, :, row, :, column]
    return (pooled / 16).reshape(batch, 16, channels)


def load_vision_state(archive, model: SigLIPViT) -> None:
    """Strictly map a standalone scanned SigLIP .npz archive onto SigLIPViT."""
    state, consumed = {}, set()
    width, depth, heads = model.width, model.depth, model.num_heads
    head_dim = width // heads

    def take(key, shape):
        if key not in archive:
            raise ValueError(f"Missing memory vision parameter: {key}")
        value = archive[key]
        if value.shape != tuple(shape) or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(
                f"Invalid FP32 memory vision parameter: {key}; expected shape {shape}"
            )
        consumed.add(key)
        return value

    def put(key, value):
        state[key] = torch.from_numpy(np.ascontiguousarray(value))

    put(
        "stem.weight",
        take("embedding/kernel", (*model.patch_size, 3, width)).transpose(3, 2, 0, 1),
    )
    put("stem.bias", take("embedding/bias", (width,)))
    put("pos_embedding", take("pos_embedding", model.pos_embedding.shape))
    block = "Transformer/encoderblock"
    for source, target in (("LayerNorm_0", "norm1"), ("LayerNorm_1", "norm2")):
        for leaf, parameter in (("scale", "weight"), ("bias", "bias")):
            values = take(f"{block}/{source}/{leaf}", (depth, width))
            for index, value in enumerate(values):
                put(f"encoder.layers.{index}.{target}.{parameter}", value)
    for source, target, inputs, outputs in (
        ("Dense_0", "fc1", width, model.mlp_dim),
        ("Dense_1", "fc2", model.mlp_dim, width),
    ):
        for leaf, parameter, shape in (
            ("kernel", "weight", (depth, inputs, outputs)),
            ("bias", "bias", (depth, outputs)),
        ):
            values = take(f"{block}/MlpBlock_0/{source}/{leaf}", shape)
            for index, value in enumerate(values):
                put(
                    f"encoder.layers.{index}.mlp.{target}.{parameter}",
                    value.T if leaf == "kernel" else value,
                )
    attention = f"{block}/MultiHeadDotProductAttention_0"
    for leaf, parameter, shape in (
        ("kernel", "weight", (depth, width, heads, head_dim)),
        ("bias", "bias", (depth, heads, head_dim)),
    ):
        values = [take(f"{attention}/{name}/{leaf}", shape) for name in ("query", "key", "value")]
        for index in range(depth):
            parts = [
                v[index].reshape(width, width).T if leaf == "kernel" else v[index].reshape(width)
                for v in values
            ]
            put(f"encoder.layers.{index}.attn.in_proj_{parameter}", np.concatenate(parts))
    kernels = take(f"{attention}/out/kernel", (depth, heads, head_dim, width))
    biases = take(f"{attention}/out/bias", (depth, width))
    for index in range(depth):
        put(f"encoder.layers.{index}.attn.out_proj.weight", kernels[index].reshape(width, width).T)
        put(f"encoder.layers.{index}.attn.out_proj.bias", biases[index])
    for leaf, parameter in (("scale", "weight"), ("bias", "bias")):
        put(f"encoder.norm.{parameter}", take(f"Transformer/encoder_norm/{leaf}", (width,)))
    put("head.weight", take("head/kernel", (width, model.head.out_features)).T)
    put("head.bias", take("head/bias", (model.head.out_features,)))
    extra = set(archive) - consumed
    if extra:
        raise ValueError(f"Unexpected memory vision parameters: {sorted(extra)}")
    model.load_state_dict(state, strict=True, assign=True)


def preprocess_frames(frames, device: torch.device) -> torch.Tensor:
    images = []
    for frame in frames:
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[-1] != 3
            or min(frame.shape[:2]) <= 0
        ):
            raise ValueError("History frames must be non-empty uint8 HWC RGB.")
        image = torch.from_numpy(frame.astype(np.float32) / 255 * 2 - 1).to(device)
        images.append(resize_with_pad_torch(image, 224, 224, antialias=True))
    if not images:
        raise ValueError("Cannot encode an empty frame batch.")
    return torch.stack(images)


class FrozenVisionEngine:
    """Bounded optional CUDA Graph wrapper for the frozen SigLIP encoder."""

    def __init__(self, model: SigLIPViT, *, cuda_graph: bool = False, max_graphs: int = 2) -> None:
        if type(max_graphs) is not int or max_graphs < 1:
            raise ValueError("Memory vision graph capacity must be positive.")
        configure_cuda_sdpa_for_groot()
        self.model = model
        self.cuda_graph = cuda_graph
        self.max_graphs = max_graphs
        self._graphs: OrderedDict[tuple, tuple] = OrderedDict()
        self._lock = threading.RLock()
        self.capture_count = 0

    @property
    def metadata(self) -> dict[str, int | bool]:
        return {
            "cuda_graph": self.cuda_graph,
            "cuda_graph_entries": len(self._graphs),
            "cuda_graph_captures": self.capture_count,
        }

    def _encode(self, images: torch.Tensor) -> torch.Tensor:
        tokens, _ = self.model(images)
        return pool_siglip_tokens(tokens).float()

    @torch.inference_mode()
    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        if not self.cuda_graph:
            return self._encode(images)
        if images.device.type != "cuda":
            raise ValueError("Memory vision CUDA Graph requires a CUDA device.")
        if self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError("Memory vision CUDA Graph requires a frozen eval model.")
        with self._lock, torch.cuda.device(images.device):
            key = (tuple(images.shape), images.dtype, images.device)
            entry = self._graphs.get(key)
            if entry is None:
                if len(self._graphs) >= self.max_graphs:
                    _, evicted = self._graphs.popitem(last=False)
                    evicted[1].synchronize()
                    del evicted
                replay = torch.cuda.make_graphed_callables(self._encode, (images.clone(),))
                ready = torch.cuda.Event()
                ready.record()
                entry = (replay, ready)
                self._graphs[key] = entry
                self.capture_count += 1
            self._graphs.move_to_end(key)
            replay, ready = entry
            stream = torch.cuda.current_stream(images.device)
            stream.wait_event(ready)
            result = replay(images).clone()
            ready.record(stream)
            return result


class TorchFrameTokenEncoder:
    """Inference/preparation frozen history encoder using bundled vision.npz weights."""

    _default_variant = "So400m/14"

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        device: str | torch.device = "cpu",
        expected_sha256: str | None = None,
        batch_size: int = 16,
        cuda_graph: bool = False,
        max_graphs: int = 2,
        _variant: str | None = None,
    ) -> None:
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("Memory vision batch_size must be a positive integer.")
        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Memory vision checkpoint not found: {checkpoint_path}")
        if expected_sha256 and content_sha256(checkpoint_path) != expected_sha256:
            raise ValueError("Memory vision content fingerprint mismatch.")
        self.device = torch.device(device)
        self.batch_size = batch_size
        variant = self._default_variant if _variant is None else _variant
        with torch.device("meta"):
            model = SigLIPViT(variant=variant, num_classes=2048)
        raw = checkpoint_path.read_bytes()
        if expected_sha256 and hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("Memory vision content fingerprint mismatch.")
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            load_vision_state(archive, model)
        configure_frozen_siglip(model)
        self.model = model.to(self.device).eval().requires_grad_(False)
        self.engine = FrozenVisionEngine(self.model, cuda_graph=cuda_graph, max_graphs=max_graphs)

    @property
    def metadata(self) -> dict[str, int | bool]:
        return self.engine.metadata

    @torch.inference_mode()
    def __call__(self, frames) -> np.ndarray:
        frames = list(frames)
        if not frames:
            raise ValueError("Cannot encode an empty frame batch.")
        output = []
        with torch.autocast(self.device.type, enabled=False):
            for start in range(0, len(frames), self.batch_size):
                images = preprocess_frames(frames[start : start + self.batch_size], self.device)
                output.append(self.engine(images).cpu().numpy())
        return np.concatenate(output)
