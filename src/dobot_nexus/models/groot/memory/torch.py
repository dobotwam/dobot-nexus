"""Width-generalized FrameSample cross-attention modulation for GR00T DiT blocks."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F

from dobot_nexus.modules.memory.torch_layers import MemoryTokenEncoder, _rms


def apply_rope(
    x: torch.Tensor, *, positions: torch.Tensor, max_wavelength: float = 10000.0
) -> torch.Tensor:
    """Apply rotary position embeddings to [B, T, H, D] attention projections in FP32."""
    head_dim = x.shape[-1]
    freq_exponents = (2.0 / head_dim) * torch.arange(
        head_dim // 2, dtype=torch.float32, device=x.device
    )
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].float() / timescale[None, None, :]
    radians = radians[..., None, :]
    sin, cos = torch.sin(radians), torch.cos(radians)
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    rotated = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return rotated.to(x.dtype)


class GrootMemoryAttention(nn.Module):
    """Grouped-query cross-attention from D-wide DiT tokens over 1024-wide memory tokens."""

    def __init__(
        self,
        rope: Callable[..., torch.Tensor] = apply_rope,
        *,
        hidden_dim: int = 1536,
        memory_dim: int = 1024,
        num_heads: int = 4,
        head_dim: int = 256,
    ) -> None:
        super().__init__()
        if hidden_dim < 1 or memory_dim < 1 or num_heads < 1 or head_dim < 2 or head_dim % 2:
            raise ValueError("Invalid GR00T memory attention dimensions.")
        self.rope = rope
        self.hidden_dim = hidden_dim
        self.memory_dim = memory_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.q_weight = nn.Parameter(torch.empty(num_heads, hidden_dim, head_dim))
        self.kv_weight = nn.Parameter(torch.empty(2, 1, memory_dim, head_dim))
        self.out_weight = nn.Parameter(torch.empty(num_heads, head_dim, hidden_dim))
        self.q_norm_scale = nn.Parameter(torch.zeros(hidden_dim))
        self.kv_norm_scale = nn.Parameter(torch.zeros(memory_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        trunc = 0.87962566103423978
        q_std = (self.hidden_dim**-0.5) / trunc
        kv_std = (self.memory_dim**-0.5) / trunc
        out_std = ((self.num_heads * self.head_dim) ** -0.5) / trunc
        nn.init.trunc_normal_(self.q_weight, std=q_std, a=-2 * q_std, b=2 * q_std)
        nn.init.trunc_normal_(self.kv_weight, std=kv_std, a=-2 * kv_std, b=2 * kv_std)
        nn.init.trunc_normal_(self.out_weight, std=out_std, a=-2 * out_std, b=2 * out_std)
        nn.init.zeros_(self.q_norm_scale)
        nn.init.zeros_(self.kv_norm_scale)

    def prepare_memory(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project one request's history K/V once before the Euler denoising loop."""
        dtype = memory.dtype
        mn = (_rms(memory) * (1 + self.kv_norm_scale.float())).to(dtype)
        k, v = torch.einsum("bsd,zkdh->zbskh", mn, self.kv_weight.to(dtype)).unbind(0)
        kp = torch.arange(memory.shape[1], device=memory.device)[None].expand(memory.shape[0], -1)
        return self.rope(k, positions=kp), v

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        mask: torch.Tensor,
        cached_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        s = memory.shape[1]
        dtype = x.dtype
        xn = (_rms(x) * (1 + self.q_norm_scale.float())).to(dtype)
        q = torch.einsum("btd,ndh->btnh", xn, self.q_weight.to(dtype))
        k, v = self.prepare_memory(memory) if cached_kv is None else cached_kv
        qp = torch.arange(s, s + t, device=x.device)[None].expand(b, -1)
        q = self.rope(q, positions=qp) * (self.head_dim**-0.5)
        q = q.reshape(b, t, 1, self.num_heads, self.head_dim)
        with torch.autocast(x.device.type, enabled=False):
            logits = torch.einsum("btkgh,bskh->bkgts", q.float(), k.float())
            logits = torch.where(mask[:, None, None, None, :], logits, -2.3819763e38)
            probs = torch.softmax(logits, dim=-1).to(dtype)
        encoded = torch.einsum("bkgts,bskh->btkgh", probs, v.to(dtype)).reshape(
            b, t, self.num_heads, self.head_dim
        )
        return torch.einsum("btnh,nhd->btd", encoded, self.out_weight.to(dtype))


class GrootMemoryModulation(nn.Module):
    """Zero-initialized affine modulation preserving exact base DiT activations at step 0."""

    def __init__(
        self,
        rope: Callable[..., torch.Tensor] = apply_rope,
        *,
        hidden_dim: int = 1536,
        memory_dim: int = 1024,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.attention = GrootMemoryAttention(
            rope, hidden_dim=hidden_dim, memory_dim=memory_dim
        )
        self.modulation = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.attention.reset_parameters()
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        mask: torch.Tensor,
        cached_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        context = self.attention(x, memory, mask, cached_kv=cached_kv)
        scale, shift = F.linear(
            context, self.modulation.weight.to(x.dtype), self.modulation.bias.to(x.dtype)
        ).chunk(2, dim=-1)
        with torch.autocast(x.device.type, enabled=False):
            modulated = x.float() * (1.0 + scale.float()) + shift.float()
        return modulated.to(x.dtype)


def install_memory(core, compute_dtype: torch.dtype) -> None:
    """Attach FrameSample encoder and per-block DiT modulations during meta construction."""
    head = getattr(core, "action_head", None)
    blocks = getattr(getattr(head, "model", None), "transformer_blocks", None)
    if head is None or not blocks:
        raise ValueError("GR00T Memory requires an action_head with DiT transformer_blocks.")
    head.memory_encoder = MemoryTokenEncoder(compute_dtype)
    for block in blocks:
        block.memory_modulation = GrootMemoryModulation(
            apply_rope, hidden_dim=int(block.dim), memory_dim=1024
        )
