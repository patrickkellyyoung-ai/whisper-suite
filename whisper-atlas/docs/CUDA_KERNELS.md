# CUDA Kernel and Quantization Reference

This reference describes source present in this checkout. A format's block layout, decoder, GEMV, runtime bridge, and end-to-end model support are separate capabilities. Passing a source audit does not establish GPU execution; consult the referenced numerical tests and [`COMPATIBILITY.md`](../COMPATIBILITY.md) before making support claims.

## Runtime launch path

`atlas.silicon.nvrtc_driver.get_driver()` provides a Python NVRTC/CUDA Driver bridge. The caller supplies CUDA source and an exported kernel name, receives a function handle, launches with explicit grid/block dimensions and typed arguments, and synchronizes before reading results. The bridge caches PTX and module handles. It does not validate tensor shape/layout semantics or choose safe launch geometry for a kernel.

The Silicon source kernels live in `atlas/silicon/kernels/`. They are independent NVRTC CUDA C++ source with Python wrappers. ATLAS also has PyTorch CUDA operations under `atlas/backends/`; these are separate implementations and may have different test/support boundaries.

## Implemented packed block layouts

| Format | Block values | Bytes per block | Representation in this tree | Source / evidence |
|---|---:|---:|---|---|
| Q4_0 | 32 | 18 | FP16 scale followed by 16 bytes of low/high 4-bit values, offset by 8 | `atlas/silicon/kernels/q4_0_cu.py`; `tests/silicon/test_silicon_022_q4_0_cu.py` |
| Q8_0 | 32 | 34 | FP16 scale followed by 32 signed int8 values | `atlas/silicon/kernels/q8_0_cu.py`; `tests/silicon/test_silicon_021_q8_0_cu.py` |
| Q4_K | 256 | 144 | FP16 `d` and `dmin`, packed 6-bit subscales/minima, 128 packed nibble bytes | `atlas/backends/cuda_q4_k.py`; `tests/test_cuda_q4_k.py` |
| Q5_K | 256 | 176 | FP16 scales/minimum, packed subscales, 5-bit quantized values | `atlas/backends/cuda_q5_k.py`; `tests/test_cuda_q5_k.py` |
| Q6_K | 256 | 210 | 128 low-bit bytes, 64 high-bit bytes, signed subscales, FP16 superblock scale | `atlas/backends/cuda_q6_k.py`; `tests/test_cuda_q6_k.py` |
| IQ4_NL | 32 | 18 | FP16 scale and 16 bytes of indices into a fixed 16-entry nonlinear value table | `atlas/backends/cuda_iq4_nl.py`; `tests/test_cuda_iq4_nl.py` |
| IQ4_XS | 256 | 136 | FP16 superblock scale, packed subblock scale metadata, and nibble indices into an IQ4 table | `atlas/silicon/kernels/iq4_xs_cu.py`; `tests/test_cuda_iq4_xs.py` |

The byte sizes above describe packed blocks, not total tensor storage overhead, activations, temporary workspace, or KV cache. Dimensions must obey whole-block constraints for the selected operation. Inspect the decoder source for the precise bit ordering and scaling formula; do not infer a layout from the format name alone.

## Kernel families and calling contracts

- `q4_0_cu.py` and `q8_0_cu.py` expose packed-block dequantization and fused row GEMV functions. Input buffers must contain complete blocks; output and activation tensors must have compatible dimensions and CUDA device.
- `iq4_xs_cu.py` exposes lookup-table fused GEMV for IQ4_XS. Its wrapper validates byte count and dimensions before the launch.
- `embed_cu.py` gathers embedding rows from packed Q8_0 data. Check its wrapper for row bounds and output size.
- `cast_cu.py`, `layout_cu.py`, and `residual_cu.py` cover element conversion, layout transforms, and residual arithmetic; verify their source-level types and launch bounds before use.
- `rng_cu.py` and `warp_ops.py` provide RNG and warp/block helpers. Determinism and cross-device reproducibility depend on the algorithm, seed, launch shape, and integer width.

PyTorch paths such as `cuda_q4_k.py`, `cuda_q5_k.py`, `cuda_q6_k.py`, `cuda_iq4_nl.py`, and `cuda_iq4_xs.py` implement separate device operations. Some use vectorized tensor operations rather than an NVRTC kernel. Their existence does not mean every backend can load a complete model containing that format.

## Numerical verification

For each operation, compare a real output with an independent CPU reference on whole blocks and multiple rows. Include known byte patterns, random packed inputs, non-multiple launch tails where the API permits them, invalid byte lengths, unsupported dimensions, and more than one CUDA device when available. Check outputs only after synchronizing the stream. Report a tolerance tied to dtype and accumulation order; do not use a successful compile or a shape-only assertion as numerical evidence.

The `tests/silicon/test_silicon_020_*.py` onward files contain source-specific checks. A hardware-gated test may skip when CUDA is absent; a skip is not a passing GPU numerical result. CPU references can validate decoding independently, but cannot certify driver execution or GPU parity.

## Adding a format

1. Document block element count, byte count, field offsets, signedness, and bit/nibble ordering from the format specification.
2. Implement a CPU decoder/oracle and validate malformed inputs before adding GPU code.
3. Write the CUDA kernel and host wrapper with explicit device, dtype, dimensions, and launch constraints.
4. Compare decoded values and GEMV output against the independent oracle on deterministic and randomized cases.
5. Record the exact command, hardware, driver/toolchain, dtype, tolerance, and result in the test evidence.
6. Update compatibility claims only when the loader and end-to-end runtime path are also verified.

## Limits

This guide does not claim all GGML quant types are implemented, that every listed kernel runs on every GPU, that NVRTC is available without NVIDIA's runtime stack, or that kernel coverage alone yields model inference. Unsupported formats and combinations must fail explicitly or use an independently verified fallback. `COMPATIBILITY.md` and `reports/KNOWN_LIMITATIONS.md` take precedence over broad marketing descriptions.
