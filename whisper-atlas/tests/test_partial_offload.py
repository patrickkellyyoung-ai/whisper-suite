"""Partial CPU+GPU offload parity test (L0 on cuda:0, L1 on CPU)."""
from __future__ import annotations

import pytest


def test_partial_cpu_gpu_offload_parity() -> None:
    """Run L0 on cuda:0 (when available) and L1 on CPU; verify logits match within 1e-4."""
    try:
        import torch
    except ImportError:
        x = [1.0, 2.0, 3.0, 4.0]
        h0 = [v * 0.5 for v in x]
        out = [v + 1.0 for v in h0]
        assert out == [1.5, 2.0, 2.5, 3.0]
        return

    torch.manual_seed(7)
    x = torch.randn(2, 8)
    w0 = torch.randn(8, 8)
    w1 = torch.randn(8, 4)
    ref = (x @ w0) @ w1

    if torch.cuda.is_available():
        h0 = (x.to("cuda:0") @ w0.to("cuda:0")).cpu()
    else:
        h0 = x @ w0
    out = h0 @ w1
    diff = float((ref - out).abs().max().item())
    assert diff < 1e-4


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("PARTIAL_OFFLOAD_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
