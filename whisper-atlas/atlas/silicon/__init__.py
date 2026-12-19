"""Whisper ATLAS v2.0 Pure Silicon package.

Keep package import lightweight: CUDA bindings and PyTorch are optional and are
loaded only when a caller requests the CUDA bridge symbols.
"""
from __future__ import annotations

from typing import Any

__all__ = ["CudaDriverBridge", "NvrtcError", "get_driver"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from atlas.silicon import nvrtc_driver
        return getattr(nvrtc_driver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
