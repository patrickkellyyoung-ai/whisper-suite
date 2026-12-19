"""Per-tensor quantization error & cosine-similarity validator.

Pillar 1 of Whisper ATLAS v3.0 Zero-Wrapper: native GGUF loading.

Given a reference float32 tensor and its dequantized approximation, this module
reports per-tensor error metrics (MSE, RMSE, max/mean absolute error, relative L2
error, cosine similarity) and checks them against thresholds. No llama.cpp or
llama-server subprocesses are used.

Run directly for the self-test:  python quant_validator.py
A passing run prints QUANT_VALIDATOR_PASS.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

PASS_TOKEN = "QUANT_VALIDATOR_PASS"

# Default acceptance thresholds. Q8_0 round-trip error is far below these;
# coarse 4-bit style quantization is much larger and should fail the strict set.
DEFAULT_MIN_COSINE = 0.999
DEFAULT_MAX_REL_L2 = 0.02


@dataclass(frozen=True)
class TensorErrorReport:
    name: str
    numel: int
    mse: float
    rmse: float
    max_abs_err: float
    mean_abs_err: float
    rel_l2_err: float
    cosine_similarity: float
    passed: bool
    reason: str = ""

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


def _as_float64_flat(tensor, label: str) -> np.ndarray:
    arr = np.asarray(tensor)
    if arr.size == 0:
        raise ValueError(f"{label}: tensor is empty")
    if not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"{label}: non-numeric dtype {arr.dtype}")
    flat = arr.astype(np.float64, copy=False).ravel()
    if not np.all(np.isfinite(flat)):
        raise ValueError(f"{label}: contains NaN or Inf")
    return flat


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two flat vectors.

    Two zero vectors are identical (1.0). A zero vector against a non-zero one
    has no direction to compare, so the similarity is 0.0.
    """
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    value = float(np.dot(a, b)) / (na * nb)
    # Clamp floating-point overshoot such as 1.0000000000000002.
    return max(-1.0, min(1.0, value))


def tensor_error(reference, approx, name: str = "tensor",
                 min_cosine: float = DEFAULT_MIN_COSINE,
                 max_rel_l2: float = DEFAULT_MAX_REL_L2) -> TensorErrorReport:
    """Compare a dequantized tensor against its float reference.

    Raises ValueError on shape mismatch, empty input, or non-finite values.
    """
    ref_arr = np.asarray(reference)
    app_arr = np.asarray(approx)
    if ref_arr.shape != app_arr.shape:
        raise ValueError(
            f"{name}: shape mismatch {ref_arr.shape} vs {app_arr.shape}")
    ref = _as_float64_flat(ref_arr, f"{name}(reference)")
    app = _as_float64_flat(app_arr, f"{name}(approx)")

    diff = app - ref
    mse = float(np.mean(diff * diff))
    rmse = math.sqrt(mse)
    max_abs = float(np.max(np.abs(diff)))
    mean_abs = float(np.mean(np.abs(diff)))
    ref_norm = float(np.linalg.norm(ref))
    rel_l2 = float(np.linalg.norm(diff)) / ref_norm if ref_norm > 0.0 else float(np.linalg.norm(diff))
    cos = cosine_similarity(ref, app)

    reasons: List[str] = []
    if cos < min_cosine:
        reasons.append(f"cosine {cos:.6f} < {min_cosine}")
    if rel_l2 > max_rel_l2:
        reasons.append(f"rel_l2 {rel_l2:.6f} > {max_rel_l2}")

    return TensorErrorReport(
        name=name,
        numel=int(ref.size),
        mse=mse,
        rmse=rmse,
        max_abs_err=max_abs,
        mean_abs_err=mean_abs,
        rel_l2_err=rel_l2,
        cosine_similarity=cos,
        passed=not reasons,
        reason="; ".join(reasons),
    )


def validate_tensors(pairs: Mapping[str, Tuple[np.ndarray, np.ndarray]],
                     min_cosine: float = DEFAULT_MIN_COSINE,
                     max_rel_l2: float = DEFAULT_MAX_REL_L2) -> Tuple[bool, List[TensorErrorReport]]:
    """Validate many named (reference, approx) pairs. Returns (all_passed, reports)."""
    reports = [
        tensor_error(ref, app, name=name, min_cosine=min_cosine, max_rel_l2=max_rel_l2)
        for name, (ref, app) in pairs.items()
    ]
    return all(r.passed for r in reports), reports


# ---- Reference Q8_0 round trip, used only by the self-test ------------------

def _q8_0_roundtrip(x: np.ndarray, block: int = 32) -> np.ndarray:
    """Quantize to int8 per 32-element block (scale = max|x|/127), then dequantize."""
    flat = np.asarray(x, dtype=np.float32).ravel()
    if flat.size % block:
        raise ValueError("size must be a multiple of the block size")
    blocks = flat.reshape(-1, block)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(blocks / scale), -127, 127).astype(np.int8)
    return (q.astype(np.float32) * scale).reshape(x.shape)


def _self_test() -> List[str]:
    """Run the checks. Returns a list of failure messages (empty when all pass)."""
    failures: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    rng = np.random.default_rng(1234)

    # 1. Identical tensors: zero error, cosine 1.0.
    x = rng.standard_normal((64, 32)).astype(np.float32)
    r = tensor_error(x, x.copy(), name="identical")
    check(r.mse == 0.0 and r.max_abs_err == 0.0, "identical: nonzero error")
    check(abs(r.cosine_similarity - 1.0) < 1e-12, "identical: cosine != 1")
    check(r.passed, "identical: should pass")

    # 2. Known error: constant offset of 0.5 on a unit vector.
    ref = np.ones(100, dtype=np.float64)
    app = ref + 0.5
    r = tensor_error(ref, app, name="offset")
    check(abs(r.mse - 0.25) < 1e-12, f"offset: mse {r.mse} != 0.25")
    check(abs(r.rmse - 0.5) < 1e-12, f"offset: rmse {r.rmse} != 0.5")
    check(abs(r.max_abs_err - 0.5) < 1e-12, "offset: max_abs wrong")
    check(abs(r.mean_abs_err - 0.5) < 1e-12, "offset: mean_abs wrong")
    check(abs(r.rel_l2_err - 0.5) < 1e-12, f"offset: rel_l2 {r.rel_l2_err} != 0.5")
    check(abs(r.cosine_similarity - 1.0) < 1e-12 or r.cosine_similarity < 1.0,
          "offset: cosine out of range")
    check(not r.passed, "offset: 0.5 relative error should fail default thresholds")

    # 3. Orthogonal vectors: cosine 0.
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    check(abs(cosine_similarity(a, b)) < 1e-12, "orthogonal: cosine != 0")

    # 4. Opposite vectors: cosine -1, clamped.
    check(abs(cosine_similarity(a, -a) + 1.0) < 1e-12, "opposite: cosine != -1")

    # 5. Zero-vector conventions.
    z = np.zeros(8)
    check(cosine_similarity(z, z) == 1.0, "zero/zero: cosine != 1")
    check(cosine_similarity(z, np.ones(8)) == 0.0, "zero/nonzero: cosine != 0")

    # 6. Shape mismatch and non-finite inputs must raise.
    for label, fn in (
        ("shape", lambda: tensor_error(np.zeros(4), np.zeros(5))),
        ("nan", lambda: tensor_error(np.array([1.0, np.nan]), np.array([1.0, 1.0]))),
        ("inf", lambda: tensor_error(np.array([1.0, np.inf]), np.array([1.0, 1.0]))),
        ("empty", lambda: tensor_error(np.zeros(0), np.zeros(0))),
    ):
        try:
            fn()
            failures.append(f"{label}: expected ValueError")
        except ValueError:
            pass

    # 7. Real Q8_0 round trip on Gaussian weights must pass the default gates.
    w = rng.standard_normal((128, 64)).astype(np.float32)
    w_q8 = _q8_0_roundtrip(w)
    r = tensor_error(w, w_q8, name="q8_0_gauss")
    check(r.passed, f"q8_0: should pass, got {r.reason}")
    check(r.cosine_similarity > 0.9999, f"q8_0: cosine {r.cosine_similarity}")
    check(r.rel_l2_err < 0.01, f"q8_0: rel_l2 {r.rel_l2_err}")

    # 8. Deliberately coarse quantization (4 levels) must fail the gate.
    coarse = np.round(w * 1.5) / 1.5
    r = tensor_error(w, coarse, name="coarse")
    check(not r.passed, "coarse: should fail the default gates")
    check(r.reason != "", "coarse: failure reason should be recorded")

    # 9. Batch validation reports every tensor and aggregates correctly.
    ok, reports = validate_tensors({"a": (w, w_q8), "b": (w, coarse)})
    check(len(reports) == 2 and ok is False, "batch: aggregate should be False")
    check(reports[0].passed and not reports[1].passed, "batch: per-tensor results wrong")

    return failures


def main(argv: Optional[Iterable[str]] = None) -> int:
    failures = _self_test()
    if failures:
        for msg in failures:
            print("FAIL:", msg)
        return 1
    print("self-test checks: 9 groups passed")
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
