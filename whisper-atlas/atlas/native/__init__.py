"""Whisper ATLAS v3.0 Zero-Wrapper Native Inference Package."""
from .v3_engine import AtlasV3Engine, detect_native_hardware

__version__ = "3.0.0"
__all__ = ["AtlasV3Engine", "detect_native_hardware", "__version__"]
