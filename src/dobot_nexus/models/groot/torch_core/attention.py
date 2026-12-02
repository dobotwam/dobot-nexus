"""Process-wide CUDA SDPA capability check for the GR00T attention widths."""

import logging
import threading

import torch
from torch.nn import functional as F

_LOCK = threading.Lock()
_CONFIGURED = False


def _probe_cuda_sdpa():
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    b300 = torch.backends.cudnn.is_available() and torch.cuda.get_device_capability() == (10, 3)
    with torch.no_grad():
        for width in (72, 48):
            q = torch.zeros((1, 1, 1, width), device="cuda", dtype=dtype)
            F.scaled_dot_product_attention(q, q, q)
            if b300:
                # The one-token dispatcher can choose Flash even when longer sequences
                # select cuDNN. Exercise the B300 cuDNN planner without changing dispatch flags.
                torch.ops.aten._scaled_dot_product_cudnn_attention(q, q, q, None, False)


def configure_cuda_sdpa_for_groot():
    global _CONFIGURED
    if _CONFIGURED or not torch.cuda.is_available():
        return
    with _LOCK:
        if _CONFIGURED:
            return
        if torch.backends.cuda.cudnn_sdp_enabled():
            try:
                _probe_cuda_sdpa()
            except RuntimeError as exc:
                message = str(exc).lower()
                if "cudnn" not in message or not (
                    "frontend" in message or "execution plan" in message
                ):
                    raise
                torch.backends.cuda.enable_cudnn_sdp(False)
                logging.getLogger(__name__).warning(
                    "Disabled cuDNN SDPA after GR00T probe: %s", exc
                )
        _CONFIGURED = True
