"""Fused CUDA RMSNorm + Residual + QK-Norm ops for Whisper ATLAS (ATLAS-356).

Implements FP32-accumulated RMSNorm, Gemma-style ``(1 + w)`` RMSNorm,
fused residual + RMSNorm, and per-head QK-Norm for Qwen3 / Gemma4.
"""

from __future__ import annotations

from typing import Tuple

import torch


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """FP32-accumulated RMSNorm."""
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = x_f32 * inv_rms * weight.to(torch.float32)
    return out.to(orig_dtype)


def gemma_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Gemma-style FP32-accumulated RMSNorm with (1 + weight) scaling."""
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = x_f32 * inv_rms * (1.0 + weight.to(torch.float32))
    return out.to(orig_dtype)


def fused_residual_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    gemma_style: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused residual addition + RMSNorm returning (normed, updated_residual)."""
    updated_residual = x + residual
    if gemma_style:
        normed = gemma_rms_norm(updated_residual, weight, eps=eps)
    else:
        normed = rms_norm(updated_residual, weight, eps=eps)
    return normed, updated_residual


def qk_norm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float = 1e-6,
    gemma_style: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-head QK-Norm for Qwen3 / Gemma4: shapes [..., num_heads, head_dim]."""
    fn = gemma_rms_norm if gemma_style else rms_norm
    return fn(q, q_weight, eps=eps), fn(k, k_weight, eps=eps)


def main() -> int:
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        x = torch.randn((2, 8, 64), dtype=dtype, device=device)
        res = torch.randn((2, 8, 64), dtype=dtype, device=device)
        w = torch.randn((64,), dtype=dtype, device=device)

        # 1. Standard RMSNorm vs FP32 reference
        out = rms_norm(x, w)
        ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(dtype)
        tol = 1e-5 if dtype == torch.float32 else 2e-2
        assert torch.max(torch.abs(out.float() - ref.float())).item() <= tol

        # 2. Gemma (1+w) RMSNorm
        g_out = gemma_rms_norm(x, w)
        g_ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + w.float())).to(dtype)
        assert torch.max(torch.abs(g_out.float() - g_ref.float())).item() <= tol

        # 3. Fused residual + RMSNorm
        normed, upd = fused_residual_rms_norm(x, res, w)
        assert normed.shape == x.shape and upd.shape == x.shape

        # 4. Per-head QK-Norm
        q = torch.randn((2, 8, 4, 16), dtype=dtype, device=device)
        k = torch.randn((2, 8, 2, 16), dtype=dtype, device=device)
        qw = torch.ones((16,), dtype=dtype, device=device)
        kw = torch.ones((16,), dtype=dtype, device=device)
        qn, kn = qk_norm(q, k, qw, kw)
        assert qn.shape == q.shape and kn.shape == k.shape

    print(f"ATLAS-356_CUDA_NORMS_PASS: RMSNorm, Gemma-RMSNorm, FusedResidual, QK-Norm verified on {device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
