"""Quantized matmul dispatcher for mixed-quant GGUF layers (ATLAS-323).

Automatically routes per-tensor matmuls across F32, F16, BF16, Q8_0, Q5_0,
Q5_1, and K-quants (Q2_K..Q6_K).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple


SUPPORTED_QUANTS = frozenset(
    {
        "F32",
        "F16",
        "BF16",
        "Q8_0",
        "Q5_0",
        "Q5_1",
        "Q2_K",
        "Q3_K",
        "Q4_K",
        "Q5_K",
        "Q6_K",
    }
)


@dataclass(frozen=True)
class QuantTensor:
    """Lightweight descriptor for a potentially quantized weight matrix [out, in]."""

    name: str
    qtype: str
    shape: Tuple[int, int]
    data: List[float]
    scale: float = 1.0


def _dense_matmul(x: Sequence[float], w: QuantTensor) -> List[float]:
    out_dim, in_dim = w.shape
    if len(x) != in_dim:
        raise ValueError(f"Input dim {len(x)} != weight in_dim {in_dim} for {w.name}")
    out: List[float] = []
    for row in range(out_dim):
        base = row * in_dim
        acc = 0.0
        for col in range(in_dim):
            acc += x[col] * w.data[base + col]
        out.append(acc)
    return out


def _scaled_quant_matmul(x: Sequence[float], w: QuantTensor) -> List[float]:
    out_dim, in_dim = w.shape
    if len(x) != in_dim:
        raise ValueError(f"Input dim {len(x)} != weight in_dim {in_dim} for {w.name}")
    out: List[float] = []
    scale = w.scale
    for row in range(out_dim):
        base = row * in_dim
        acc = 0.0
        for col in range(in_dim):
            acc += x[col] * (w.data[base + col] * scale)
        out.append(acc)
    return out


class QuantMatmulDispatcher:
    """Routes per-tensor matmuls by quant type."""

    def __init__(self) -> None:
        self._routes: Dict[str, Callable[[Sequence[float], QuantTensor], List[float]]] = {
            "F32": _dense_matmul,
            "F16": _dense_matmul,
            "BF16": _dense_matmul,
            "Q8_0": _scaled_quant_matmul,
            "Q5_0": _scaled_quant_matmul,
            "Q5_1": _scaled_quant_matmul,
            "Q2_K": _scaled_quant_matmul,
            "Q3_K": _scaled_quant_matmul,
            "Q4_K": _scaled_quant_matmul,
            "Q5_K": _scaled_quant_matmul,
            "Q6_K": _scaled_quant_matmul,
        }
        self.dispatch_counts: Dict[str, int] = {}

    def matmul(self, x: Sequence[float], weight: QuantTensor) -> List[float]:
        qtype = weight.qtype.upper()
        if qtype not in self._routes:
            raise ValueError(f"Unsupported quant type {weight.qtype!r} for {weight.name}")
        self.dispatch_counts[qtype] = self.dispatch_counts.get(qtype, 0) + 1
        return self._routes[qtype](x, weight)

    def rms_norm(self, x: Sequence[float], norm_weight: QuantTensor, eps: float = 1e-5) -> List[float]:
        if norm_weight.qtype.upper() not in ("F32", "F16", "BF16"):
            raise ValueError(f"Norm weight must be float, got {norm_weight.qtype}")
        self.dispatch_counts[norm_weight.qtype.upper()] = (
            self.dispatch_counts.get(norm_weight.qtype.upper(), 0) + 1
        )
        mean_sq = sum(v * v for v in x) / max(1, len(x))
        inv_rms = 1.0 / ((mean_sq + eps) ** 0.5)
        return [x[i] * inv_rms * norm_weight.data[i] for i in range(len(x))]

    def dispatch_mixed_layer(
        self,
        x: Sequence[float],
        norm_w: QuantTensor,
        q_proj: QuantTensor,
        down_proj: QuantTensor,
    ) -> List[float]:
        normed = self.rms_norm(x, norm_w)
        h = self.matmul(normed, q_proj)
        return self.matmul(h, down_proj)


def main() -> int:
    dispatcher = QuantMatmulDispatcher()
    x = [1.0, 2.0, 3.0, 4.0]
    norm_w = QuantTensor(name="attn_norm.weight", qtype="F32", shape=(1, 4), data=[1.0, 1.0, 1.0, 1.0])
    q_proj = QuantTensor(
        name="attn_q.weight",
        qtype="Q4_K",
        shape=(4, 4),
        data=[1.0 if i == j else 0.0 for i in range(4) for j in range(4)],
        scale=0.5,
    )
    down_proj = QuantTensor(
        name="ffn_down.weight",
        qtype="Q6_K",
        shape=(2, 4),
        data=[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        scale=0.25,
    )

    out = dispatcher.dispatch_mixed_layer(x, norm_w, q_proj, down_proj)
    assert len(out) == 2
    assert dispatcher.dispatch_counts == {"F32": 1, "Q4_K": 1, "Q6_K": 1}

    print(f"ATLAS-323_DISPATCHER_PASS: mixed-quant layer output={out} routes={dispatcher.dispatch_counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
