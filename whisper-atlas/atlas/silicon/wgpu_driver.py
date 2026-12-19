"""Whisper ATLAS v2.0 Pure Silicon — Universal Cross-GPU WGSL Driver (Vulkan / DX12 / Metal).

Zero llama.cpp. Zero vendor lock-in.
Compiles and executes original WGSL compute shaders on:
  - AMD Radeon (Vulkan / DirectX 12)
  - Intel Arc & Integrated Graphics (Vulkan / DirectX 12)
  - Apple Silicon M1–M4 (Metal)
  - NVIDIA RTX/GTX (Vulkan / DirectX 12 fallback when NVRTC CUDA is not selected)
  - CPU WARP / SwiftShader fallback
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import wgpu


@dataclass(frozen=True)
class WgpuAdapterInfo:
    index: int
    device: str
    vendor: str
    backend_type: str
    adapter_type: str
    description: str


class WgpuComputeDriver:
    """Universal cross-vendor GPU compute launcher powered by wgpu-native (Rust)."""

    def __init__(
        self,
        adapter_index: int | None = None,
        prefer_vendor: str | None = None,
        prefer_backend: str = "Vulkan",
        required_features: Sequence[str] = (),
    ) -> None:
        self._adapters = list(wgpu.gpu.enumerate_adapters_sync())
        if not self._adapters:
            raise RuntimeError("No wgpu-compatible GPU/Vulkan/DX12/Metal adapters found.")

        selected = None
        if adapter_index is not None:
            selected = self._adapters[adapter_index]
        else:
            # Filter by vendor and backend preference
            candidates = self._adapters
            if prefer_vendor:
                v_low = prefer_vendor.lower()
                v_matches = [
                    a for a in candidates
                    if v_low in str(a.info.get("device", "")).lower()
                    or v_low in str(a.info.get("vendor", "")).lower()
                ]
                if v_matches:
                    candidates = v_matches
            b_matches = [
                a for a in candidates
                if str(a.info.get("backend_type", "")).lower() == prefer_backend.lower()
            ]
            if b_matches:
                candidates = b_matches
            # Prefer DiscreteGPU over IntegratedGPU over CPU unless vendor was explicitly requested
            if not prefer_vendor:
                discrete = [a for a in candidates if a.info.get("adapter_type") == "DiscreteGPU"]
                if discrete:
                    candidates = discrete
            selected = candidates[0]

        self.adapter = selected
        self.info = WgpuAdapterInfo(
            index=self._adapters.index(selected),
            device=str(selected.info.get("device", "Unknown")),
            vendor=str(selected.info.get("vendor", "Unknown")),
            backend_type=str(selected.info.get("backend_type", "Unknown")),
            adapter_type=str(selected.info.get("adapter_type", "Unknown")),
            description=str(selected.info.get("description", "")),
        )
        self.device = self.adapter.request_device_sync(required_features=required_features)
        self._pipeline_cache: dict[tuple[str, str], Any] = {}

    @staticmethod
    def list_adapters() -> list[WgpuAdapterInfo]:
        out: list[WgpuAdapterInfo] = []
        for idx, a in enumerate(wgpu.gpu.enumerate_adapters_sync()):
            out.append(
                WgpuAdapterInfo(
                    index=idx,
                    device=str(a.info.get("device", "Unknown")),
                    vendor=str(a.info.get("vendor", "Unknown")),
                    backend_type=str(a.info.get("backend_type", "Unknown")),
                    adapter_type=str(a.info.get("adapter_type", "Unknown")),
                    description=str(a.info.get("description", "")),
                )
            )
        return out

    def compile_compute(self, wgsl_source: str, entry_point: str = "main") -> Any:
        key = (hashlib.sha256(wgsl_source.encode("utf-8")).hexdigest()[:16], entry_point)
        if key not in self._pipeline_cache:
            module = self.device.create_shader_module(code=wgsl_source)
            pipeline = self.device.create_compute_pipeline(
                layout="auto",
                compute={"module": module, "entry_point": entry_point},
            )
            self._pipeline_cache[key] = pipeline
        return self._pipeline_cache[key]

    def create_storage_buffer(self, data: np.ndarray, read_only: bool = True) -> Any:
        arr = np.ascontiguousarray(data)
        usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        if not read_only:
            usage |= wgpu.BufferUsage.COPY_SRC
        return self.device.create_buffer_with_data(data=arr, usage=usage)

    def create_empty_storage_buffer(self, nbytes: int) -> Any:
        return self.device.create_buffer(
            size=max(4, int(nbytes)),
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST,
        )

    def create_uniform_buffer(self, data: np.ndarray) -> Any:
        arr = np.ascontiguousarray(data)
        return self.device.create_buffer_with_data(
            data=arr,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )

    def create_bind_group(self, pipeline: Any, bindings: Sequence[Any]) -> Any:
        entries = [
            {"binding": i, "resource": {"buffer": buf, "offset": 0, "size": buf.size}}
            for i, buf in enumerate(bindings)
        ]
        return self.device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=entries,
        )

    def dispatch(
        self,
        pipeline: Any,
        bindings: Sequence[Any],
        workgroups: tuple[int, int, int],
    ) -> None:
        bind_group = self.create_bind_group(pipeline, bindings)
        encoder = self.device.create_command_encoder()
        pass_enc = encoder.begin_compute_pass()
        pass_enc.set_pipeline(pipeline)
        pass_enc.set_bind_group(0, bind_group)
        pass_enc.dispatch_workgroups(int(workgroups[0]), int(workgroups[1]), int(workgroups[2]))
        pass_enc.end()
        self.device.queue.submit([encoder.finish()])

    def read_buffer(self, buf: Any, dtype: Any, shape: tuple[int, ...]) -> np.ndarray:
        raw = self.device.queue.read_buffer(buf)
        return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()


_DRIVER_CACHE: dict[tuple[int | None, str | None, str, tuple[str, ...]], WgpuComputeDriver] = {}


def get_wgpu_driver(
    adapter_index: int | None = None,
    prefer_vendor: str | None = None,
    prefer_backend: str = "Vulkan",
    required_features: Sequence[str] = (),
) -> WgpuComputeDriver:
    features = tuple(sorted(set(required_features)))
    key = (adapter_index, prefer_vendor, prefer_backend, features)
    if key not in _DRIVER_CACHE:
        _DRIVER_CACHE[key] = WgpuComputeDriver(
            adapter_index=adapter_index,
            prefer_vendor=prefer_vendor,
            prefer_backend=prefer_backend,
            required_features=features,
        )
    return _DRIVER_CACHE[key]
