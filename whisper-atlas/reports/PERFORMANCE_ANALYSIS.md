# Whisper ATLAS — Performance Analysis (ATLAS-288)

Ranked bottleneck analysis of the reference (Python/NumPy) and Torch
CPU/CUDA paths, measured on the golden tiny Llama fixture
(2 layers, hidden 64, vocab 256, 21 tensors, ~427 KB) on 2026-12-11.
Every number below was measured in this run; nothing is estimated or
copied from other reports. The profiling script used is retained in
the verification test (`tests/qa/test_performance_analysis.py`
re-runs the profile and timing checks).

## Environment

| Item | Value |
|---|---|
| CPU | Intel64 Family 6 Model 198 Stepping 2, GenuineIntel (Windows, AMD64) |
| GPU | 2 × NVIDIA GeForce RTX 3050 (device 0 profiled) |
| Python | 3.12 |
| NumPy | 2.5.4 |
| Torch | 2.6.0+cu124, CUDA available, 2 devices |

## Measured timings (medians)

| Path | Workload | Median |
|---|---|---:|
| NumPy forward (`test_numerical_quant.forward`) | seq 5 | 0.3441 ms |
| NumPy forward | seq 128 | 6.8176 ms |
| Torch CPU forward (same math) | seq 128 | 3.5880 ms |
| Torch CUDA forward (same math) | seq 128 | 6.0924 ms |
| Torch CPU matmul 1024×1024 | 1 matmul | 1.6434 ms |
| Torch CUDA matmul 1024×1024 | 1 matmul | 0.5615 ms |
| GGUF inspect (`atlas.inspector`, header only) | golden F32 file | 0.1178 ms |
| GGUF open + dequantize all tensors | golden Q8 file, 21 tensors | 0.3137 ms |

Cross-checks run in the same session:

- Torch-CPU forward vs NumPy forward max logit diff: **8.55e-07**
  (the two implementations are numerically the same model).
- CUDA matmul speedup at 1024³: **2.927×** (1.6434 / 0.5615 ms).
- CUDA forward speedup at seq 128: **0.589×** — the CUDA forward is
  *slower* than CPU (6.0924 ms vs 3.5880 ms) despite the matmul win.

## CPU profile (cProfile, NumPy forward, seq 128 × 30 runs)

7801 function calls in 0.199 s under the profiler (≈6.6 ms/forward):

| Function | Calls | Cumulative | Share |
|---|---:|---:|---:|
| `forward` (total) | 30 | 0.199 s | 100% |
| `einsum` (attention scores/values) | 120 | 0.081 s | 41% |
| `_rope` | 120 | 0.014 s | 7% |
| `_rms` | 150 | 0.008 s | 4% |
| `_silu` | 60 | 0.005 s | 3% |

Attention `einsum` calls (QK^T and attn·V for 2 layers × 2 einsums ×
30 runs) dominate: one sub-path class at 41% of cumulative time,
before counting the projection matmuls inside `forward`'s own
tottime (0.068 s).

## Top 5 optimization opportunities (ranked)

### 1. Fuse attention score/value computation (41% of profiled time)
`einsum` cumulative 0.081 s of 0.199 s is the single largest
sub-function cost. Opportunity: a fused attention kernel (flash-style
online softmax, single pass over K/V) instead of materializing
`[heads, q, k]` scores plus two einsums. Expected ceiling from this
profile: up to ~41% of forward time on CPU-class implementations.

### 2. Fix small-sequence CUDA launch overhead (measured regression)
At seq 128 the CUDA forward (6.0924 ms) is **0.589×** the CPU forward
(3.5880 ms) even though the same device runs a 1024³ matmul **2.927×**
faster (0.5615 ms vs 1.6434 ms). The tiny model's many small kernels
are launch/latency bound, not FLOP bound. Opportunity: batched
prefill (amortize launches over samples), CUDA graphs / persistent
kernels for decode steps, and fused elementwise+norm kernels to cut
kernel count per layer.

### 3. Vectorize RoPE with precomputed cos/sin tables (7% of profile)
`_rope` costs 0.014 s cumulative (120 calls) in the Python loop over
dimension pairs, recomputing trig per call. Opportunity: precompute
per-position cos/sin tables once per sequence length (or use the Rust
`ops::rope` kernel, ATLAS-106) and apply with one broadcast multiply.

### 4. Fuse RMSNorm reductions (150 calls, 0.008 s cumulative, plus ufunc overhead)
RMSNorm appears 5× per layer-count-per-forward; its separate
mean/reduce/sqrt/divide passes show up across `reduce`, `max`, `sum`
and `mean` rows of the profile. Opportunity: single-pass fused norm
kernels (Rust `ops::norm`, ATLAS-105) avoiding temporary buffers.

### 5. Keep load-path work zero-copy (0.1178 ms inspect / 0.3137 ms dequantize-all)
Header-only inspection of the golden file costs 0.1178 ms median and
open+dequantize-all-Q8 costs 0.3137 ms for 21 tensors (~427 KB) —
already linear and cheap at fixture scale, but dequantize-all
materializes every tensor. At real-model scale this is the difference
between touching pages and not touching them: keep the mmap/view
paths (Rust `gguf::reader`, ATLAS-044/045 metadata-only open) as the
default and dequantize lazily per-tensor on demand.

## Caveats

- The golden model is tiny (hidden 64, 2 layers): absolute ms figures
  do not extrapolate to production checkpoints; the *rankings* and the
  CUDA-launch-overhead inversion at small sizes do.
- Timings are single-machine medians (30–100 reps); expect ±10–20%
  run-to-run variance under concurrent swarm load.
- CUDA numbers use Torch's CUDA backend as the reference backend;
  the native Rust/CUDA kernels (Epic 10) are measured separately when
  they land.
