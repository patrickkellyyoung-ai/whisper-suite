# Whisper ATLAS: known limitations

This is a source-backed capability boundary, not a claim that every recognized
model runs. A file being discovered, parsed, or accepted by a tensor validator is
not proof of inference support. `INFERENCE_VERIFIED` requires a passing numerical
record for the exact format/architecture/dtype/backend combination.

## Architecture boundary

The configuration validator lists `llama`, `mistral`, and `qwen2`.
The concrete Llama and Qwen2 tensor validators check required names and shapes.
This does not certify every variant in those families: the CUDA reference model
implements a particular RMSNorm/RoPE/GQA/SwiGLU topology.

Other architecture identifiers require an independently implemented and verified
plugin. In particular, do not infer support for Mixtral/other MoE, Qwen3,
Gemma, Phi, Falcon, GPT-NeoX, Mamba/other state-space models, encoder-decoder
models, or multimodal/audio/vision models from discovery or a filename.
Mistral recognition is not a guarantee of sliding-window/variant-specific math.
Qwen2 recognition alone is not proof that every bias, tied embedding, RoPE
variant, or long-context configuration is handled by every execution backend.

Evidence: `atlas/arch/validator.py`, `atlas/arch/llama.py`,
`atlas/arch/qwen2.py`, `atlas/backends/torch_cuda_model.py`.

## Quantization and dtype boundaries

| Layer | Implemented boundary | Do not claim |
| --- | --- | --- |
| Llama/Qwen2 tensor validation | Float weights `F32`, `F16`, `BF16`; weight labels `I8`, `Q8_0`, `Q4_0` also accepted | Acceptance by validation is not execution support |
| GGUF storage descriptors | Explicit descriptors for `F32`, `F16`, `BF16`, `I8`, `Q8_0`, `Q4_0` | Parsing every GGML type or arbitrary packed layouts |
| Native CPU matmul dispatch | `F32`, `F16`, `Q8_0`, `Q4_0`; quantized inner dimensions must be multiples of 32 | BF16/I8 dispatch just because the reader accepts them |
| PyTorch mmap bridge | Explicit scalar dtype map, including `F32`, `F16`, `BF16`, `I8` | Packed `Q8_0`/`Q4_0` storage automatically becoming a torch tensor |
| Torch CUDA model loader | Floating weights converted to F32; I8 requires per-tensor scale metadata | General upstream block-Q8 decoding or packed-Q4 model loading |
| Native CUDA quant kernels | Separate Q8_0/Q4_0 kernels exist | Whole-model quantized loading, parity, or speed based solely on kernel existence |

All quant formats outside these explicitly implemented sets are unsupported at
the relevant layer until a reader, kernel, loader, and numerical test exist.
Examples include `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `Q4_1`,
`Q5_0`, `Q5_1`, IQ formats, GPTQ, AWQ, NF4, and FP8. Their presence in model
metadata or a planner's arithmetic is not an inference-support promise.
The golden GGUF I8 fixtures' custom per-tensor scales are not interchangeable
with the standard Q8_0 block format.

Evidence: `atlas_core/src/gguf/quant.rs`, `atlas_core/src/ops/dispatch.rs`,
`atlas/backends/torch_bridge.py`, `atlas/backends/torch_cuda_model.py`,
`atlas_core/src/cuda/kernels/q8_matmul.rs`,
`atlas_core/src/cuda/kernels/q4_matmul.rs`.

## Backend and platform boundaries

The shipped default registry names are `cpu-native`, `native-cuda`, and
`torch-cuda`. Availability is a runtime probe, not a model-specific verification.
Native adapters require a compatible `atlas_core` shared library and ABI/FFI
symbols. Torch CUDA requires PyTorch and a working NVIDIA CUDA runtime.
There is no shipped default Vulkan, Metal/MPS, ROCm/HIP, DirectML, OpenCL,
WebGPU, or remote-provider execution backend.

The native CUDA loader uses Windows `kernel32`, `nvcuda.dll`, and
`cublas64_12.dll`; this is not evidence of a portable native CUDA build.
The native full-forward entry point operates on F32 weight vectors, embeds
tokens and projects the LM head on the CPU, and calls CUDA for intermediate
blocks/norms. "PyTorch-free" does not mean every operation or weight is GPU
resident. A successful native kernel or symbol probe alone does not prove
end-to-end parity for an arbitrary external GGUF or Safetensors model.

Evidence: `atlas/backends/registry.py`, `atlas/backends/native_cuda.py`,
`atlas/backends/cpu_native.py`, `atlas_core/src/cuda/loader.rs`,
`atlas_core/src/cuda/model.rs`.

## Memory, serving, and validation caveats

- Zero-copy registration means no duplicate weight files on disk. GPU loading
  still transfers weights and the Torch loader creates CPU/GPU allocations;
  it is not zero RAM/VRAM cost or universally zero transient copying.
- Virtual mmap length is not resident RAM. Process RSS includes resident
  file-backed pages. CUDA allocator bytes include CUDA KV buffers; KV bytes
  must not be added again. Allocator reserved bytes can remain after tensors
  are released; this is different from a live-allocation leak.
- A placement plan is an arithmetic budget, not proof of an executor honoring
  that placement. Multi-GPU/CPU offload support requires actual model-path
  parity and release tests, not only a device map.
- The basic `atlas.api.server.create_server` exposes health/readiness/metrics.
  OpenAI chat routes are mounted by `create_openai_server`; an example curl
  command does not mean every server entry point mounts every API.
- The interactive chat CLI currently constructs a golden-model backend.
  Changing the displayed alias does not establish arbitrary registered-model
  loading. Hosted WhisperCLI routing is separate; only the explicit `local:`
  route targets loopback ATLAS without hosted-provider keys.
- Golden tiny models and API contract tests do not establish production-model
  throughput, quality, context limits, or universal OpenAI/Ollama compatibility.
  CUDA memory cleanup tests may need process isolation to avoid allocations
  retained by unrelated tests. No external benchmark win is claimed here.

Evidence: `atlas/memory/diagnostics.py`, `atlas/backends/placement_report.py`,
`atlas/backends/torch_kv_cache.py`, `atlas/api/server.py`,
`atlas/api/openai_http.py`, `atlas/cli/chat.py`, `tests/test_gpu_cleanup.py`.

## Executable verification

From the project root:

```powershell
python tests\test_known_limitations.py
```

This checks real unsupported-architecture rejection, packed/unknown dtype
rejection in the mmap bridge, absent-backend rejection, and the compatibility
ladder's refusal to certify an unverified combination. It also verifies that
the evidence paths above exist. It does not manufacture support records, claim
a full release gate, or alter weights.
