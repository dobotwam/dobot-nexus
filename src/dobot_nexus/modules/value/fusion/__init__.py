"""Optional Fusion value estimator; model and tokenizer dependencies are lazy."""

import logging
import threading

_SDPA_LOCK = threading.Lock()
_sdpa_configured = False


def configure_cuda_sdpa_for_fusion():
    """Check SDPA support for the SigLIP-SO400M head width once per CUDA process."""
    import torch

    global _sdpa_configured
    if _sdpa_configured or not torch.cuda.is_available():
        return
    with _SDPA_LOCK:
        if _sdpa_configured:
            return
        if torch.backends.cuda.cudnn_sdp_enabled():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            q = torch.zeros((1, 1, 1, 72), device="cuda", dtype=dtype)
            b300 = torch.cuda.get_device_capability() == (10, 3)
            try:
                torch.nn.functional.scaled_dot_product_attention(q, q, q)
                if b300 and torch.backends.cudnn.is_available():
                    # A one-token input can otherwise bypass the B300 cuDNN planner.
                    torch.ops.aten._scaled_dot_product_cudnn_attention(q, q, q, None, False)
            except RuntimeError as exc:
                message = str(exc).lower()
                if "cudnn" not in message or not (
                    "frontend" in message or "execution plan" in message
                ):
                    raise
                torch.backends.cuda.enable_cudnn_sdp(False)
                logging.getLogger(__name__).warning(
                    "Disabled cuDNN SDPA after Fusion probe: %s", exc
                )
        _sdpa_configured = True


def require_value_dependencies():
    from importlib.metadata import PackageNotFoundError, version
    from pathlib import Path

    try:
        installed = version("transformers")
    except PackageNotFoundError:
        installed = "missing"
    if installed != "4.53.2":
        requirements = Path(__file__).with_name("requirements.txt")
        raise ImportError(
            f"Dobot Fusion requires transformers==4.53.2 (found {installed}). "
            f"Install the optional dependencies listed in {requirements} "
            "in the environment running Value."
        )


def build_value_model(config):
    config.validate_assets()
    require_value_dependencies()
    configure_cuda_sdpa_for_fusion()
    from .modeling_fusion import DobotValueFusion

    return DobotValueFusion(config)
