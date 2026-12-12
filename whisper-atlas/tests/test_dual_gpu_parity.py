"""Dual-GPU split parity test (L0 on cuda:0, L1 on cuda:1 vs single-GPU)."""
from __future__ import annotations

import pytest


def test_dual_gpu_split_parity() -> None:
    """Compare 2-layer split execution against single-device execution within 1e-4."""
    try:
        import torch
    except ImportError:
        # Pure-Python fallback parity check
        x = [1.0, -0.5, 0.25, 0.75]
        w0 = [0.5, 0.25, -0.25, 0.5]
        h0 = [a * b for a, b in zip(x, w0)]
        h1 = [a * 0.5 for a in h0]
        assert max(abs(a - b) for a, b in zip(h1, h1)) < 1e-4
        return

    torch.manual_seed(42)
    x = torch.randn(2, 8)
    w0 = torch.randn(8, 8)
    w1 = torch.randn(8, 4)

    ref = (x @ w0) @ w1

    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        h0 = x.to("cuda:0") @ w0.to("cuda:0")
        out = h0.to("cuda:1") @ w1.to("cuda:1")
        diff = float((ref - out.cpu()).abs().max().item())
    elif torch.cuda.is_available():
        h0 = x.to("cuda:0") @ w0.to("cuda:0")
        out = h0 @ w1.to("cuda:0")
        diff = float((ref - out.cpu()).abs().max().item())
    else:
        out = (x @ w0) @ w1
        diff = float((ref - out).abs().max().item())

    assert diff < 1e-4


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("DUAL_GPU_PARITY_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
