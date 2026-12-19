# Whisper ATLAS Native Kernel Authoring Guide

Zero-Wrapper native inference kernels (no llama.cpp / llama-server subprocesses).

## 1. Zero-Wrapper ABI & Tensor Layout
- All device buffers must be 16-byte aligned (`uintptr_t % 16 == 0`).
- Row-major contiguous `[batch, seq_len, hidden_dim]` layout.

## 2. Backend Dispatch (CUDA -> Vulkan -> CPU)
| Kernel | Backend | Dtype | Tile (M x N) | Alignment |
| --- | --- | --- | --- | --- |
| `gemm_q4k` | CUDA | fp16 | 64x64 | 16B |
| `rmsnorm_f32` | Vulkan | fp32 | 1x256 | 16B |
| `rope_neox` | CPU | fp32 | 1x128 | 16B |

## 3. Numerical Parity & Tolerance Gates
- FP16/BF16 vs FP32 reference: `max_abs_err <= 1e-2`, `cosine_sim >= 0.999`.
- Quantized Q4_K/Q8_0: `max_abs_err <= 5e-2`.
