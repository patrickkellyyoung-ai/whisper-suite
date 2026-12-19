# Cross-GPU Architecture and Hardware Matrix

This document separates the code paths that exist from hardware/model combinations proven by recorded tests. The current compatibility report is the source of truth for end-to-end inference evidence; it records only **2 of 108** combinations verified on its run and explicitly limits that evidence to bundled tiny fixtures. An adapter being enumerable or a shader compiling is not whole-model inference support.

## Compute paths

| Path | Host/API | Compute input | Hardware boundary | Evidence boundary |
|---|---|---|---|---|
| NVRTC CUDA | `atlas.silicon.nvrtc_driver.get_driver()` | CUDA C++ source compiled to PTX at runtime | NVIDIA CUDA Driver API, NVRTC, compatible device; current bridge also uses PyTorch device/context management | Kernel-specific tests establish only their operation and tested device/configuration |
| wgpu | `atlas.silicon.wgpu_driver.get_wgpu_driver()` | WGSL compute shader | Adapter and backend available through `wgpu-native`; backend may be Vulkan, DX12, or Metal depending on platform and installed driver | Adapter enumeration and shader tests do not prove transformer/model inference |
| Native CPU | `CpuNativeBackend` / `atlas_core` ABI | Native ATLAS CPU operations | Supported host architecture plus built library exposing required ABI/symbols | Only reported available when runtime ABI checks pass; consult compatibility report for fixture-level inference tests |
| PyTorch CUDA | ATLAS PyTorch backend modules | Torch tensors and supported operations | Supported PyTorch/CUDA install and NVIDIA device | Operation tests and end-to-end compatibility cells are separate evidence |

The wgpu driver enumerates adapters, can filter by vendor string/backend preference, creates compute pipelines, storage/uniform buffers, dispatches workgroups, and reads buffers. The code uses the selected adapter's device API. It does not translate NVRTC CUDA source into WGSL, and it does not promise that all shader features or quantized kernels run on all adapters.

The WGSL shader subset currently present under `atlas/silicon/wgpu/kernels/` includes IQ4_XS-related work. `atlas/silicon/wgpu/adapters.py` provides adapter listing/selection utilities. See `tests/silicon/test_day0_wgpu_cross_gpu.py`, `test_silicon_151_adapters.py`, and shader-specific tests for the exact exercised paths and hardware gates.

## Vendor and backend matrix

| Vendor/platform | Candidate API/backend | What must be available | Inference status |
|---|---|---|---|
| NVIDIA | NVRTC CUDA; optionally Vulkan through wgpu | NVIDIA driver, NVRTC runtime and required device/context support; or a working Vulkan wgpu adapter | Only specific tested operations/configurations are evidenced. CUDA kernel availability does not establish full-model coverage. |
| AMD | Vulkan or DX12 through wgpu where supported by the host runtime | Installed graphics driver and matching wgpu-native backend/adapter | Unverified unless a test run names the adapter and verifies the target workload. |
| Intel | Vulkan or DX12 through wgpu where supported by the host runtime | Installed graphics driver and matching wgpu-native backend/adapter | Unverified unless a test run names the adapter and verifies the target workload. |
| Apple | Metal through wgpu where supported by the platform runtime | Supported Apple OS/device and Metal-capable wgpu-native build | Unverified unless a Metal adapter and target workload are tested on that platform. |
| CPU | Native CPU ABI or a specific CPU-capable shader adapter | Built/available CPU implementation; for wgpu, a runtime-provided CPU adapter | Not an automatic substitute for missing operators or unsupported formats. |

This table is a discovery and validation checklist, not a claim that each vendor path is currently shipped or tested. HIP/ROCm and native Metal are not implied by the existence of CUDA or wgpu code. Do not report them as supported until corresponding bridge code, build instructions, hardware tests, and end-to-end results are checked in.

## Adapter selection behavior

`WgpuComputeDriver` can select by explicit adapter index, optional vendor substring, and preferred backend name. Without an explicit vendor, it prefers a discrete adapter if one matches and otherwise uses the filtered candidate order. Call `list_adapters()` to inspect reported device, vendor, backend type, adapter type, and description before choosing. Selection failures should be surfaced to the caller; an adapter's presence does not establish shader feature compatibility.

## Validation for a new GPU path

1. Record OS, device name, driver, graphics/CUDA API, runtime version, and adapter identity.
2. Verify enumeration, device creation, and a minimal compute dispatch on that device.
3. Compare kernel outputs against an independent CPU oracle using deterministic and edge-case inputs.
4. Check precision, integer behavior, alignment, buffer limits, and out-of-bounds tails.
5. Run the format-specific operation and then the model-level fixture through the actual backend.
6. Publish only the exact tested combinations; keep unavailable, skipped, and untested cells explicit.

For current model/backend evidence, see [`COMPATIBILITY.md`](../COMPATIBILITY.md) and [`reports/KNOWN_LIMITATIONS.md`](../reports/KNOWN_LIMITATIONS.md). A passing adapter smoke test is useful evidence for the compute API, but it is not a passing model-inference test.
