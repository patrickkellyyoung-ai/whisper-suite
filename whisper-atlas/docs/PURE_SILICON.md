# Whisper ATLAS v2.0: Pure Silicon Architecture

This guide describes the repository's native compute direction and the concrete runtime components currently present. “Pure Silicon” here means ATLAS-owned readers, runtime bridges, kernels, and backend code. It is not a blanket claim that every model architecture, quantization, or GPU vendor is supported. Use [`COMPATIBILITY.md`](../COMPATIBILITY.md) and [`reports/KNOWN_LIMITATIONS.md`](../reports/KNOWN_LIMITATIONS.md) as the evidence boundary for a particular checkout.

## Runtime layers

```text
Model file (GGUF / Safetensors)
        │
        ▼
Read-only tensor sources and metadata
        │
        ▼
Architecture validation and backend selection
        │
        ├── Native CPU backend (Rust C ABI when built and available)
        ├── Native CUDA backend (Rust C ABI when built and available)
        ├── PyTorch CUDA model path (where implemented)
        └── Silicon NVRTC bridge for original CUDA kernels
```

The layers have distinct responsibilities. A parser recognizing a model is not proof that a backend can execute it. Backend availability depends on the native library and its declared ABI. The NVRTC bridge compiles CUDA C++ source into PTX and loads/launches kernels through the CUDA Driver API; by itself it does not load an entire transformer or implement model scheduling.

## Native NVRTC path

`atlas.silicon.nvrtc_driver` provides `get_driver()`, `compile_to_ptx(...)`, `get_function(...)`, and `launch(...)`. It locates the NVRTC DLL shipped with PyTorch on Windows, initializes the NVIDIA driver, caches compiled PTX under the user's ATLAS cache directory, and caches loaded modules/functions in process. `get_function` activates the requested PyTorch CUDA device before loading a module. Kernel arguments are passed as typed ctypes scalars or tensors, and the caller remains responsible for synchronization, stream correctness, launch geometry, memory lifetime, and numerical validation.

Minimal usage on a configured CUDA host:

```python
import ctypes
import torch
from atlas.silicon.nvrtc_driver import get_driver

source = r\"\"\"
extern \"C\" __global__ void add_one(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] + 1.0f;
}
\"\"\"
driver = get_driver()
x = torch.arange(1024, device="cuda", dtype=torch.float32)
y = torch.empty_like(x)
kernel = driver.get_function(source, "add_one")
driver.launch(kernel, ((x.numel() + 255) // 256, 1, 1), (256, 1, 1),
              [x, y, ctypes.c_int32(x.numel())],
              stream_ptr=torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
assert torch.equal(y, x + 1)
```

This example demonstrates the bridge contract, not transformer inference or a performance result. A runtime without PyTorch CUDA, NVRTC, a compatible NVIDIA driver, or a usable GPU should report the limitation and select an available backend instead of pretending the kernel ran.

## CPU and CUDA backend selection

ATLAS exposes `ExecutionBackend` and backend registry abstractions. The CPU-native and native-CUDA adapters report availability from the actual `atlas_core` library, ABI, and required symbols. Silicon's `CpuFallbackDispatcher` probes the NVRTC/CUDA path lazily and selects a native CUDA model backend only when both the device bridge and model backend report usable. Otherwise it selects CPU-native and preserves the fallback reason. CPU selection does not guarantee inference: the native CPU library must also be built and available.

The fit planner uses each device's measured free and total memory independently. It reserves configurable headroom per card and assigns ordered layer byte estimates to devices only when the layer fits; remaining layers spill to CPU. VRAM is never treated as one pooled address space. A plan is an estimate: allocations made by other processes after probing can still cause runtime OOM.

## Kernel development loop

1. Write a small, original CUDA kernel with a clear input/output contract.
2. Validate shapes, dtypes, alignment, strides, and launch bounds on the host.
3. Compile with NVRTC through the bridge and retain the compiler log on errors.
4. Compare output against a trusted CPU reference over edge cases and representative dimensions.
5. Exercise every supported device and stream path; synchronize before checking asynchronous results.
6. Measure warm and cold paths separately and disclose hardware, compiler, dtype, shape, and tolerances.

The bridge uses `--use_fast_math`; numerical tolerances should account for operation ordering and the selected math mode. Test scalar tails and zero/small dimensions explicitly. Avoid claiming support based only on successful compilation.

## Quantization and support evidence

Storage parsing, dequantization, matrix operations, model loading, and end-to-end generation are separate support gates. A kernel for a quantized block does not imply whole-model support for that format. Check `COMPATIBILITY.md` for verified combinations and `reports/KNOWN_LIMITATIONS.md` for explicit exclusions. Keep fallback behavior visible in logs and metadata, and fail clearly when no backend can execute the requested operation.

## Portability and limitations

NVRTC and `nvcuda.dll` are NVIDIA-specific. The separate wgpu driver covers a different shader and adapter path; its existence does not make CUDA source portable to Vulkan, DX12, or Metal. CPU is the portability fallback only where a real CPU implementation exists. Device discovery may fail because of driver initialization, permissions, missing libraries, or runtime incompatibility, and should be treated as unavailable rather than as a zero-error GPU result.

This document intentionally reports no speedup, universal device support, model coverage, or zero-dependency guarantee beyond the specific modules and evidence present in the repository. Recheck the compatibility report and run the target-platform tests for every release candidate.
