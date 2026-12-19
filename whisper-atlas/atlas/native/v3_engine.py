"""Whisper ATLAS v3.0 Zero-Wrapper — Unified Native Engine Facade.

Stitches the 5 ATLAS v3.0 pillars (gguf, runtime, text, perf, cutover) into a
single importable runtime with live NVIDIA CUDA Driver + NVRTC 12.4 and Vulkan
hardware probing, zero llama-server subprocess dependency.
"""
from __future__ import annotations

import ctypes
import importlib
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

ATLAS_NATIVE_DIR = Path(__file__).resolve().parent
PILLARS = ("gguf", "runtime", "text", "perf", "cutover")


def detect_native_hardware() -> Dict[str, Any]:
    """Probe live CUDA driver (nvcuda.dll), NVRTC runtime, and Vulkan availability."""
    info: Dict[str, Any] = {
        "cuda_driver": False,
        "cuda_device_count": 0,
        "nvrtc_available": False,
        "nvrtc_version": None,
        "nvrtc_dll": None,
        "vulkan_available": False,
        "backend": "cpu",
    }

    # Check Vulkan loader
    if os.name == "nt":
        info["vulkan_available"] = os.path.exists(r"C:\Windows\System32\vulkan-1.dll")
    else:
        info["vulkan_available"] = os.path.exists("/usr/lib/x86_64-linux-gnu/libvulkan.so.1")

    # Check CUDA driver via nvcuda.dll / libcuda.so
    try:
        cuda = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        if cuda.cuInit(0) == 0:
            cnt = ctypes.c_int(0)
            if cuda.cuDeviceGetCount(ctypes.byref(cnt)) == 0:
                info["cuda_driver"] = True
                info["cuda_device_count"] = int(cnt.value)
    except Exception:
        pass

    # Check NVRTC runtime (including torch/lib on Windows)
    candidates: List[Path] = []
    for sp in sys.path:
        torch_lib = Path(sp) / "torch" / "lib"
        if torch_lib.is_dir():
            candidates.extend(sorted(torch_lib.glob("nvrtc64*.dll")))
    if os.name == "nt":
        candidates.append(Path("nvrtc64_120_0.dll"))
    else:
        candidates.append(Path("libnvrtc.so"))

    for cand in candidates:
        try:
            if cand.is_file():
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(str(cand.parent))
                nvrtc = ctypes.CDLL(str(cand))
            else:
                nvrtc = ctypes.CDLL(str(cand))
            maj, min_ = ctypes.c_int(0), ctypes.c_int(0)
            if nvrtc.nvrtcVersion(ctypes.byref(maj), ctypes.byref(min_)) == 0:
                info["nvrtc_available"] = True
                info["nvrtc_version"] = f"{maj.value}.{min_.value}"
                info["nvrtc_dll"] = str(cand)
                break
        except Exception:
            continue

    if info["cuda_driver"] and info["cuda_device_count"] > 0 and info["nvrtc_available"]:
        info["backend"] = "cuda_nvrtc"
    elif info["vulkan_available"]:
        info["backend"] = "vulkan"
    else:
        info["backend"] = "cpu"
    return info


class AtlasV3Engine:
    """Unified entry point for Whisper ATLAS v3.0 Zero-Wrapper."""

    version = "3.0.0"
    zero_wrapper = True

    def __init__(self) -> None:
        self.hardware = detect_native_hardware()
        self.pillars = self.discover_pillars()

    def discover_pillars(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for pillar in PILLARS:
            pdir = ATLAS_NATIVE_DIR / pillar
            if pdir.is_dir():
                out[pillar] = sorted(
                    f.stem for f in pdir.glob("*.py") if f.name != "__init__.py" and not f.name.startswith("test_")
                )
            else:
                out[pillar] = []
        return out

    def load_module(self, pillar: str, module_name: str) -> Any:
        if pillar not in PILLARS:
            raise ValueError(f"Unknown ATLAS v3 pillar: {pillar}")
        return importlib.import_module(f"atlas.native.{pillar}.{module_name}")

    def status(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "zero_wrapper": self.zero_wrapper,
            "backend": self.hardware["backend"],
            "hardware": self.hardware,
            "pillar_counts": {k: len(v) for k, v in self.pillars.items()},
            "total_native_modules": sum(len(v) for v in self.pillars.values()),
        }


if __name__ == "__main__":
    import json
    print(json.dumps(AtlasV3Engine().status(), indent=2))
