"""MUSA backend initialization and native FP64 ATen operator registration."""

import torch

_MUSA_PATCHED = False


def init_musa_backend():
    """Register native MUSA FP64 PrivateUse1 kernels when torch_musa is available."""
    global _MUSA_PATCHED
    if _MUSA_PATCHED:
        return
    try:
        import torch_musa  # noqa: F401
    except ImportError:
        return
    if not (hasattr(torch, "musa") and torch.musa.is_available()):
        return
    try:
        from . import _musa_fp64_ops
    except ImportError:
        return
    _musa_fp64_ops.register_ops()
    _MUSA_PATCHED = True
