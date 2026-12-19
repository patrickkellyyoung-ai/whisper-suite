# Whisper ATLAS v2.0: Pure-Silicon draft

The native path compiles first-party CUDA source at runtime with
`atlas.silicon.nvrtc_driver.get_driver()`, loads its PTX with the CUDA Driver
API, and launches directly on the GPU. The examples below make **zero
llama.cpp or llama-server calls**. They need neither `nvcc` nor an external
model server; they do need working CUDA hardware, PyTorch, and NVRTC/driver
libraries. This is a development draft, not a claim that the installed
package version is already 2.0.

## Components and verified boundaries

| Component | Native behavior |
| --- | --- |
| GGUF source and packed upload | Map metadata/tensor ranges and upload original packed blocks without CPU weight dequantization. |
| `quant_linear` | Dispatch supported quantized projections to original NVRTC kernels. A real Q8_0 GGUF projection was verified with LoRA. |
| Normalization, RoPE, SwiGLU | FP32 intermediate math with FP32/FP16/BF16 storage; learned RMS/QK normalization and Normal/NeoX RoPE have CPU-double numerical oracles. |
| `gqa_decode` | Latest-position GQA/MQA attention reads strided KV caches directly; no repeated KV buffer or context-sized score tensor. |
| `CPUEmbeddingStreamer` | Keep the embedding table mapped on CPU; decode and transfer only bounded selected rows in F32/F16/BF16/Q8_0. |
| `LoRARuntime` | Load standard PEFT Safetensors A/B pairs and add native FP32 low-rank updates to a caller-provided base projection. |
| `TelemetryStream` | Measure monotonic TTFT, separate producer/stream decode rates, and live CUDA memory without resetting shared allocator statistics. |
| Continuous batching | Five active scheduler slots with paged KV accounting; real CUDA token-math stress verified continuous admission and page reclamation. |

These are composable runtime boundaries, not proof of an automatically wired
full model for every architecture. Existing v1.0 backends remain in the
repository. Do not interpret the zero-external-server examples as a blanket
certification of every legacy fallback or optional backend.

## Run a native GQA decode

From an environment where `atlas` is importable, this executes a real NVRTC
kernel on CUDA device 0:

```python
import torch
from atlas.silicon.gqa_attn import gqa_decode

query = torch.arange(8 * 32, dtype=torch.float32, device="cuda:0").reshape(1, 8, 32) / 256
keys = torch.arange(2 * 7 * 32, dtype=torch.float32, device="cuda:0").reshape(1, 2, 7, 32) / 512
values = torch.sin(keys)
output = gqa_decode(query, keys, values)
print("GQA", tuple(output.shape))
```

The result is `(1, 8, 32)`. Query heads are grouped over two original KV heads.
Only past/current KV positions belong in this latest-position decode API.
It is inference-only; detach gradient-bearing tensors explicitly. Full
prefill and other attention variants have separate APIs.

## Lossless BF16 Safetensors transport

The WSC1 bit-plane codec preserves all raw 16-bit patterns. The WASF file
envelope preserves the **entire original Safetensors file**, including JSON
metadata, non-BF16 tensor bytes, and an odd final byte. It never converts
those opaque bytes to floating-point values.

With an existing `weights.safetensors` containing a nonempty BF16 tensor:

```python
from pathlib import Path
from atlas.silicon.cli_compress import compress_safetensors, decompress_safetensors

source = Path("weights.safetensors")
archive = Path("weights.wsc")
restored = Path("restored.safetensors")
compressed = compress_safetensors(source, archive)
decoded = decompress_safetensors(archive, restored)
assert source.read_bytes() == restored.read_bytes()
print("LOSSLESS", decoded["sha256"])
```

Compression is CPU streaming; optional `cuda_profile=True` measures actual
BF16 exponent histograms using NVRTC. Existing output files are refused
unless replacement is explicitly requested. Decoding checks SHA-256,
Safetensors validity, original size, and a configurable output-size limit.
Some inputs grow rather than shrink; losslessness is guaranteed, not a
universal compression ratio.

The installed command routes to the same implementation:

```powershell
python -m atlas compress weights.safetensors --output weights.wsc --cuda-profile --device 0
python -m atlas compress weights.wsc --output restored.safetensors --decompress
```

Standard PEFT LoRA adapters must supply configuration or explicit alpha.
DoRA, RSLoRA, per-module rank/alpha patterns, and automatic architecture
name remapping are not supported by the documented LoRA component.

## Measured cold/warm PTX startup

`benchmarks\ptx_cache_bench_result.json` contains three measured pairs from a
6 GiB RTX 3050 (`compute_86`). Each cold and warm sample runs in a fresh Python
process and verifies all 513 outputs of an original affine CUDA kernel.
Nonce-named PTX entries ensure real cold compilation; the warm process reads
the identical disk PTX. Only these private benchmark entries are removed.

| Median, milliseconds | Cold | Warm |
| --- | ---: | ---: |
| PTX compilation / disk read | 20.2192 | 0.3618 |
| Instrumented kernel startup | 93.3399 | 69.2276 |
| Whole child-process wall time | 1893.6951 | 1881.9271 |

The kernel-startup ratio was 1.3483x in this sample. Startup includes bridge
construction, compilation/read, module/buffer setup and first launch **after
CUDA architecture discovery**. Process wall time also includes Python imports
and verification. These are not model TTFT, language-model token throughput,
cold OS page-cache timings, or guaranteed speedups on another machine.

To collect fresh measurements without clearing shared caches:

```powershell
python benchmarks\ptx_cache_bench.py --device 0 --repeats 3 --output measured_ptx.json
```

The acceptance runs also exercised the second RTX 3050. Large real-model
context length, full architecture coverage, and 26B/35B model throughput must
be established by their own engine/model tests, not inferred from these
component benchmarks.
