"""Native arithmetic boundaries for the legacy inference compile profile.

Inductor can fuse tensor casts, masks, layouts and BF16 pointwise work around
these calls. GEMMs, reductions, transcendentals and FP32 add/sub rounding keep
ATen implementations. This module is imported lazily by the inference engine;
training does not dispatch through these inference-only custom operators.
"""

import torch
import torch.nn.functional as F


@torch.library.custom_op("nexus_pi05_legacy::add", mutates_args=())
def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x + y


@add.register_fake
def _(x, y):
    return x + y


@torch.library.custom_op("nexus_pi05_legacy::linear", mutates_args=())
def _linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    return F.linear(x, weight, bias)


@_linear.register_fake
def _(x, weight, bias):
    return F.linear(x, weight, bias)


@torch.library.custom_op("nexus_pi05_legacy::matmul", mutates_args=())
def _matmul(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.matmul(x, weight)


@_matmul.register_fake
def _(x, weight):
    return torch.matmul(x, weight)


@torch.library.custom_op("nexus_pi05_legacy::einsum", mutates_args=())
def _einsum(equation: str, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.einsum(equation, x, y)


@_einsum.register_fake
def _(equation, x, y):
    return torch.einsum(equation, x, y)


def _autocast_operand(value):
    # AOT compilation does not carry the surrounding autocast state into an
    # opaque custom-op kernel. Keep GEMM input casts outside that boundary so
    # mixed FP32 parameters / BF16 activations work in eager and compiled code.
    # Respect disabled regions (notably OpenPiLinear) and FP64's AMP exemption.
    if (value is not None and value.is_floating_point() and value.dtype != torch.float64
            and torch.is_autocast_enabled(value.device.type)):
        return value.to(torch.get_autocast_dtype(value.device.type))
    return value


def linear(x, weight, bias):
    return _linear(_autocast_operand(x), _autocast_operand(weight), _autocast_operand(bias))


def matmul(x, weight):
    return _matmul(_autocast_operand(x), _autocast_operand(weight))


def einsum(equation, x, y):
    return _einsum(equation, _autocast_operand(x), _autocast_operand(y))


@torch.library.custom_op("nexus_pi05_legacy::softmax", mutates_args=())
def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    return F.softmax(x, dim=dim)


@softmax.register_fake
def _(x, dim):
    return F.softmax(x, dim=dim)


@torch.library.custom_op("nexus_pi05_legacy::gelu_glu", mutates_args=())
def gelu_glu(gate: torch.Tensor, value: torch.Tensor, approximate: str = "none") -> torch.Tensor:
    return F.gelu(gate, approximate=approximate) * value


@gelu_glu.register_fake
def _(gate, value, approximate="none"):
    return F.gelu(gate, approximate=approximate) * value


@torch.library.custom_op("nexus_pi05_legacy::silu", mutates_args=())
def silu(x: torch.Tensor) -> torch.Tensor:
    return F.silu(x)


@silu.register_fake
def _(x):
    return F.silu(x)


@torch.library.custom_op("nexus_pi05_legacy::rms_inverse", mutates_args=())
def rms_inverse(x: torch.Tensor) -> torch.Tensor:
    return torch.rsqrt(torch.mean(x.float() ** 2, dim=-1, keepdim=True) + 1e-06)


@rms_inverse.register_fake
def _(x):
    return torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32)


@torch.library.custom_op("nexus_pi05_legacy::rope_angles", mutates_args=())
def rope_angles(positions: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    exponents = (
        2.0 / head_dim * torch.arange(head_dim // 2, device=positions.device, dtype=torch.float32)
    )
    radians = positions[..., None].float() / (10000.0**exponents)[None, None, :]
    radians = radians[..., None, :]
    return (torch.sin(radians), torch.cos(radians))


@rope_angles.register_fake
def _(positions, head_dim):
    shape = (*positions.shape, 1, head_dim // 2)
    return (
        torch.empty(shape, device=positions.device, dtype=torch.float32),
        torch.empty(shape, device=positions.device, dtype=torch.float32),
    )


def rope(x, *, positions, max_wavelength=10000.0):
    sin, cos = positions
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat([sub(x1 * cos, x2 * sin), add(x2 * cos, x1 * sin)], dim=-1).to(x.dtype)


@torch.library.custom_op("nexus_pi05_legacy::time_embedding", mutates_args=())
def _time_embedding(
    pos: torch.Tensor, embedding_dim: int, min_period: float = 0.004, max_period: float = 4.0,
    autocast_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    # CUDA autocast changes the einsum output before sin/cos, even though its
    # operands are FP32. Carry that state explicitly across the opaque boundary.
    with torch.autocast(pos.device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
        fraction = torch.linspace(
            0.0, 1.0, embedding_dim // 2, device=pos.device, dtype=torch.float32
        )
        period = min_period * (max_period / min_period) ** fraction
        inv_period = 1.0 / period * 2 * torch.pi
        radians = (
            torch.einsum("i,j->ij", pos.float(), inv_period)
            if pos.dim() == 1
            else torch.einsum("...i,j->...ij", pos.float(), inv_period)
        )
        return torch.cat([torch.sin(radians), torch.cos(radians)], dim=-1).to(pos.dtype)


@_time_embedding.register_fake
def _(pos, embedding_dim, min_period=0.004, max_period=4.0, autocast_dtype=None):
    return torch.empty((*pos.shape, embedding_dim), device=pos.device, dtype=pos.dtype)


def time_embedding(pos, embedding_dim, min_period=0.004, max_period=4.0):
    dtype = (torch.get_autocast_dtype(pos.device.type)
             if torch.is_autocast_enabled(pos.device.type) else None)
    return _time_embedding(pos, embedding_dim, min_period, max_period, dtype)


@torch.library.custom_op("nexus_pi05_legacy::sub", mutates_args=())
def sub(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x - y


@sub.register_fake
def _(x, y):
    return x - y


def project(module, value):
    from dobot_nexus.models.pi05.torch_core.numerics import InputDtypeLinear

    if isinstance(module, InputDtypeLinear):
        return linear(value, module.weight.to(value.dtype),
                      module.bias.to(value.dtype) if module.bias is not None else None)
    if type(module) is not torch.nn.Linear:
        raise ValueError("Pi0.5 legacy compilation requires unwrapped nn.Linear projections.")
    return linear(value, module.weight, module.bias)
