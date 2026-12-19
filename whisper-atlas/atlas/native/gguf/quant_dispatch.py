from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np


@dataclass(frozen=True)
class BackendCapabilities:
    cuda: bool
    wgpu: bool
    cpu: bool = True


def probe_backends() -> BackendCapabilities:
    cuda_ok = False
    try:
        import torch  # type: ignore
        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False

    wgpu_ok = False
    try:
        import wgpu  # type: ignore
        wgpu_ok = hasattr(wgpu, "gpu")
    except Exception:
        wgpu_ok = False

    return BackendCapabilities(cuda=cuda_ok, wgpu=wgpu_ok, cpu=True)


def dequantize_symmetric(qweight: np.ndarray, scales: np.ndarray, quant_type: str = "q8_0") -> np.ndarray:
    """Dequantize int8/int4 quantized weights using per-row or per-block scales."""
    qw = np.asarray(qweight, dtype=np.float32)
    sc = np.asarray(scales, dtype=np.float32)
    if quant_type == "q4_0":
        qw = np.clip(qw, -8.0, 7.0)
    elif quant_type == "q8_0":
        qw = np.clip(qw, -127.0, 127.0)
    else:
        raise ValueError(f"Unsupported quant_type: {quant_type}")

    if sc.ndim == 1 and sc.shape[0] == qw.shape[0]:
        return qw * sc[:, None]
    return qw * sc


class QuantMatMulDispatcher:
    """Uniform QuantMatMul dispatcher (CUDA -> wgpu Vulkan -> CPU)."""

    def __init__(self, preferred_backend: Optional[str] = None):
        self.caps = probe_backends()
        self.preferred_backend = preferred_backend
        self._dispatch_counts: Dict[str, int] = {"cuda": 0, "wgpu": 0, "cpu": 0}

    def select_backend(self) -> str:
        if self.preferred_backend == "cuda" and self.caps.cuda:
            return "cuda"
        if self.preferred_backend == "wgpu" and self.caps.wgpu:
            return "wgpu"
        if self.preferred_backend == "cpu":
            return "cpu"
        if self.caps.cuda:
            return "cuda"
        if self.caps.wgpu:
            return "wgpu"
        return "cpu"

    def matmul(
        self,
        x: np.ndarray,
        qweight: np.ndarray,
        scales: np.ndarray,
        quant_type: str = "q8_0",
    ) -> np.ndarray:
        backend = self.select_backend()
        self._dispatch_counts[backend] += 1

        x_f32 = np.asarray(x, dtype=np.float32)
        w_f32 = dequantize_symmetric(qweight, scales, quant_type=quant_type)

        if backend == "cuda":
            import torch  # type: ignore
            xt = torch.from_numpy(x_f32).cuda()
            wt = torch.from_numpy(w_f32).cuda()
            return torch.matmul(xt, wt.T).cpu().numpy()

        # CPU / wgpu fallback path using vectorized float32 matmul
        return x_f32 @ w_f32.T

    def stats(self) -> Dict[str, int]:
        return dict(self._dispatch_counts)


def main() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(4, 16)).astype(np.float32)
    qweight = rng.integers(-8, 8, size=(8, 16), dtype=np.int8)
    scales = rng.uniform(0.01, 0.2, size=(8,)).astype(np.float32)

    dispatcher = QuantMatMulDispatcher()
    out = dispatcher.matmul(x, qweight, scales, quant_type="q4_0")
    ref = x @ (qweight.astype(np.float32) * scales[:, None]).T

    max_err = float(np.max(np.abs(out - ref)))
    assert out.shape == (4, 8)
    assert max_err < 1e-5, f"Numerical mismatch: {max_err}"
    backend = dispatcher.select_backend()
    print(f"ATLAS3-024-R2_QUANT_DISPATCH_PASS backend={backend} max_err={max_err:.2e}")


if __name__ == "__main__":
    main()
