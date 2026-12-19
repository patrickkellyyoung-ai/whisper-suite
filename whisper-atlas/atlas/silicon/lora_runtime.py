"""Inference-only PEFT LoRA loader and native additive projection updates.

Standard A/B matrices load from real Safetensors, with explicit alpha/rank
scaling. FP32 CUDA compute adds to an existing base projection, without
changing GGUF weights. Architecture-specific name mapping belongs to callers.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.pop(0)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import ctypes
import json
import math
import re
import threading
from dataclasses import dataclass

import torch

from atlas.silicon.kernels.warp_ops import WARP_OPS_CUH
from atlas.silicon.nvrtc_driver import get_driver
from atlas.sources.safetensors_source import SafetensorsTensorSource

_WEIGHT = re.compile(r"(.+)\.lora_([AB])(?:\.default)?\.weight")
_DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
LORA_CU = WARP_OPS_CUH + r'''
extern "C" __global__ void lora_down(const float* x, const float* a, float* hidden,
                                   int rank, int inputs) {
    int row = blockIdx.x / rank;
    int component = blockIdx.x % rank;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < inputs; i += blockDim.x)
        sum += x[(unsigned long long)row * inputs + i]
             * a[(unsigned long long)component * inputs + i];
    sum = atlas_silicon::block_sum(sum);
    if (threadIdx.x == 0) hidden[blockIdx.x] = sum;
}
extern "C" __global__ void lora_up_add(const float* hidden, const float* b,
    const float* base, float* out, int rank, int outputs, unsigned long long count, float scale) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    unsigned long long row = index / outputs;
    int column = index % outputs;
    float sum = 0.0f;
    for (int r = 0; r < rank; ++r)
        sum += hidden[row * rank + r] * b[(unsigned long long)column * rank + r];
    out[index] = base[index] + scale * sum;
}
'''


@dataclass(frozen=True)
class LoRAModule:
    a: torch.Tensor
    b: torch.Tensor
    scale: float


class LoRARuntime:
    def __init__(self, modules: dict[str, LoRAModule], device: int):
        self._modules = modules
        self.device = device
        self._closed = False
        self._lock = threading.RLock()

    @property
    def module_names(self) -> tuple[str, ...]:
        return tuple(self._modules)

    @classmethod
    def load(cls, path: str | Path, *, device: int = 0, alpha: float | None = None,
             max_adapter_bytes: int = 512 * 1024**2) -> LoRARuntime:
        if type(device) is not int or not 0 <= device < torch.cuda.device_count():
            raise ValueError("CUDA device index is unavailable")
        if type(max_adapter_bytes) is not int or max_adapter_bytes < 1:
            raise ValueError("max_adapter_bytes must be a positive integer")
        path = Path(path)
        weights = path / "adapter_model.safetensors" if path.is_dir() else path
        config_file = weights.parent / "adapter_config.json"
        config = {}
        if config_file.exists():
            config = json.loads(config_file.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise ValueError("adapter_config.json must be an object")
            if config.get("peft_type", "LORA") != "LORA":
                raise ValueError("only PEFT LoRA adapters are supported")
            unsupported = ("use_dora", "use_rslora", "fan_in_fan_out", "rank_pattern",
                           "alpha_pattern", "modules_to_save")
            if any(config.get(name) for name in unsupported) or config.get("bias", "none") != "none":
                raise ValueError("DoRA/RSLoRA/transposed/pattern/bias adapters are unsupported")
        elif alpha is None:
            raise FileNotFoundError(f"missing adapter configuration; supply alpha explicitly: {config_file}")
        scaling = config.get("lora_alpha") if alpha is None else alpha
        if isinstance(scaling, bool) or not isinstance(scaling, (int, float)) or not math.isfinite(scaling):
            raise ValueError("LoRA alpha must be explicitly specified and finite")
        configured_rank = config.get("r")
        if configured_rank is not None and (type(configured_rank) is not int or configured_rank < 1):
            raise ValueError("configured LoRA rank must be a positive integer")
        with SafetensorsTensorSource(weights) as source:
            pairs = {}
            total_bytes = 0
            for info in source.list_tensors():
                match = _WEIGHT.fullmatch(info.name)
                if match is None or info.dtype not in _DTYPES or len(info.shape) != 2 or min(info.shape) < 1:
                    raise ValueError(f"unsupported LoRA tensor: {info.name} ({info.dtype}, {info.shape})")
                module = match[1].removeprefix("base_model.model.")
                component = match[2]
                if component in pairs.setdefault(module, {}):
                    raise ValueError(f"duplicate LoRA component: {module}.{component}")
                pairs[module][component] = info
                total_bytes += math.prod(info.shape) * 4
            if not pairs or total_bytes > max_adapter_bytes:
                raise ValueError("adapter is empty or exceeds decoded GPU byte budget")
            for module, pair in pairs.items():
                if set(pair) != {"A", "B"} or pair["A"].shape[0] != pair["B"].shape[1]:
                    raise ValueError(f"missing or incompatible LoRA A/B pair: {module}")
                rank = pair["A"].shape[0]
                if configured_rank is not None and rank != configured_rank:
                    raise ValueError(f"LoRA matrix rank disagrees with configuration: {module}")
                if not math.isfinite(ctypes.c_float(scaling / rank).value):
                    raise ValueError("LoRA alpha/rank exceeds finite float32 range")
            modules = {}
            with torch.cuda.device(device):
                get_driver()
                for module, pair in pairs.items():
                    loaded = {}
                    for component, info in pair.items():
                        view = source.read_tensor_view(info.name)
                        try:
                            cpu = torch.frombuffer(bytearray(view), dtype=_DTYPES[info.dtype]).reshape(info.shape)
                            loaded[component] = cpu.to(device=f"cuda:{device}", dtype=torch.float32)
                        finally:
                            view.release()
                        if not torch.isfinite(loaded[component]).all():
                            raise ValueError(f"nonfinite LoRA weights: {info.name}")
                    modules[module] = LoRAModule(loaded["A"], loaded["B"],
                                                 ctypes.c_float(scaling / pair["A"].shape[0]).value)
        return cls(modules, device)

    def apply(self, module: str, inputs: torch.Tensor, base_output: torch.Tensor) -> torch.Tensor:
        with self._lock:
            if self._closed:
                raise ValueError("LoRA runtime is closed")
            if module not in self._modules:
                raise KeyError(f"LoRA module is not loaded: {module}")
            pair = self._modules[module]
            tensors = (inputs, base_output)
            if any(not isinstance(tensor, torch.Tensor) for tensor in tensors):
                raise TypeError("inputs and base_output must be tensors")
            if any(tensor.device != pair.a.device or tensor.dtype != torch.float32 for tensor in tensors):
                raise ValueError("inputs and base_output must be FP32 on the adapter CUDA device")
            if any(not tensor.is_contiguous() or tensor.requires_grad for tensor in tensors):
                raise ValueError("LoRA inputs must be contiguous inference-only tensors")
            rank, width = pair.a.shape
            outputs = pair.b.shape[0]
            if (inputs.ndim < 1 or inputs.shape[-1] != width
                    or base_output.shape != (*inputs.shape[:-1], outputs)):
                raise ValueError("input/base projection dimensions disagree with LoRA matrices")
            rows = inputs.numel() // width
            if max(rows * rank, width, outputs, rank) > 2**31 - 1:
                raise ValueError("LoRA launch dimensions exceed INT_MAX")
            with torch.cuda.device(self.device):
                output = torch.empty_like(base_output)
                if rows == 0:
                    return output
                hidden = torch.empty((rows, rank), dtype=torch.float32, device=pair.a.device)
                driver = get_driver()
                down = driver.get_function(LORA_CU, "lora_down", device_idx=self.device)
                up = driver.get_function(LORA_CU, "lora_up_add", device_idx=self.device)
                stream = torch.cuda.current_stream(self.device)
                driver.launch(down, (rows * rank, 1, 1), (128, 1, 1),
                              [inputs, pair.a, hidden, rank, width], stream_ptr=stream.cuda_stream)
                count = output.numel()
                if (count + 255) // 256 > 2**31 - 1:
                    raise ValueError("LoRA output grid exceeds INT_MAX")
                driver.launch(up, ((count + 255) // 256, 1, 1), (256, 1, 1),
                              [hidden, pair.b, base_output, output, rank, outputs,
                               ctypes.c_uint64(count), pair.scale], stream_ptr=stream.cuda_stream)
                for tensor in (inputs, base_output, pair.a, pair.b, hidden):
                    tensor.record_stream(stream)
                return output

    def close(self) -> None:
        with self._lock:
            self._modules.clear()
            self._closed = True

    def __enter__(self) -> LoRARuntime:
        if self._closed:
            raise ValueError("LoRA runtime is closed")
        return self

    def __exit__(self, *_) -> None:
        self.close()


def main() -> int:
    import pytest
    code = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "silicon" /
                           "test_silicon_102_lora_runtime.py"), "-q"])
    if code == 0:
        print("SILICON-102 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
