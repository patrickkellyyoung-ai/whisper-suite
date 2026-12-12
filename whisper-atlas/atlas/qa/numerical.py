"""ATLAS-119: numerical comparison harness for candidate vs golden logits.

``compare_logits`` reports ``max_abs``, ``mean_abs``, ``relative_err``
(``L2(candidate-reference) / (L2(reference) + eps)``) and per-row top-5
agreement (fraction of rows whose top-5 index sets match, plus the exact
top-1 agreement). A comparison passes only when max_abs and relative_err are
within tolerance and top-5 agreement is at/above threshold — a deliberately
perturbed tensor (shifted, scaled, NaN/Inf, sign-flipped) fails.

Inputs may be nested lists/tuples or any object exposing ``shape``/``tolist``
(e.g. a numpy array); numpy is not required. ``load_npy`` reads ``.npy``
v1/v2 files with a small built-in parser (little-endian f4/f8/i4/i8/u1,
C-order), so the golden ``expected_logits_f32.npy`` can be compared from the
CLI without third-party imports:

    python -m atlas.qa.numerical candidate.npy golden.npy
        [--atol 1e-3] [--rtol 1e-3] [--top5-min 0.8] [--json out.json]
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import struct
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

DEFAULT_ATOL = 1e-3
DEFAULT_RTOL = 1e-3
DEFAULT_TOP5_MIN = 0.8


@dataclass
class ComparisonResult:
    shape: tuple[int, ...]
    n_elements: int
    max_abs: float
    mean_abs: float
    relative_err: float
    top5_agreement: float
    top1_agreement: float
    rows_compared: int
    passed: bool
    reasons: list[str] = field(default_factory=list)
    atol: float = DEFAULT_ATOL
    rtol: float = DEFAULT_RTOL
    top5_min: float = DEFAULT_TOP5_MIN

    # Descriptive aliases (same values, friendlier names for callers).
    @property
    def max_abs_error(self) -> float:
        return self.max_abs

    @property
    def mean_abs_error(self) -> float:
        return self.mean_abs

    @property
    def relative_error(self) -> float:
        return self.relative_err

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _to_nested(value: Any) -> Any:
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    return value


def _flatten(value: Any, shape: tuple[int, ...] | None = None,
             out: list[float] | None = None) -> tuple[tuple[int, ...], list[float]]:
    if out is None:
        out = []
    if isinstance(value, (list, tuple)):
        child_shape = None
        for item in value:
            s, _ = _flatten(item, None, out)
            if child_shape is None:
                child_shape = s
            elif s != child_shape:
                raise ValueError("ragged nested sequence: rows have differing shapes")
        return (len(value),) + (child_shape or ()), out
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"logits must be numbers, got {type(value).__name__}: {value!r}")
    out.append(float(value))
    return (), out


def _rows(flat: list[float], shape: tuple[int, ...]) -> list[list[float]]:
    """One row per position along the last axis (vocab axis for logits)."""
    if not shape:
        return [[flat[0]]]
    if len(shape) == 1:
        return [flat]
    width = shape[-1]
    count = math.prod(shape[:-1])
    return [flat[i * width:(i + 1) * width] for i in range(count)]


def _top_k(row: Sequence[float], k: int) -> list[int]:
    return sorted(range(len(row)), key=lambda i: (-row[i], i))[:k]


def compare_logits(candidate: Any, reference: Any,
                   atol: float = DEFAULT_ATOL, rtol: float = DEFAULT_RTOL,
                   top5_min: float = DEFAULT_TOP5_MIN) -> ComparisonResult:
    """Compare candidate logits against a golden reference. Raises on bad shapes."""
    if atol < 0 or rtol < 0:
        raise ValueError("atol/rtol must be non-negative")
    if not (0.0 <= top5_min <= 1.0):
        raise ValueError("top5_min must be within [0, 1]")
    c_shape, c_flat = _flatten(_to_nested(candidate))
    r_shape, r_flat = _flatten(_to_nested(reference))
    if c_shape != r_shape:
        raise ValueError(f"shape mismatch: candidate {c_shape} vs reference {r_shape}")
    if not c_flat:
        raise ValueError("cannot compare empty tensors")

    reasons: list[str] = []
    if any(not math.isfinite(x) for x in c_flat):
        reasons.append("candidate contains NaN or Inf")
    if any(not math.isfinite(x) for x in r_flat):
        reasons.append("reference contains NaN or Inf")

    diffs = [abs(a - b) for a, b in zip(c_flat, r_flat)]
    max_abs = max(diffs)
    mean_abs = sum(diffs) / len(diffs)
    l2_diff = math.sqrt(sum(d * d for d in diffs))
    l2_ref = math.sqrt(sum(x * x for x in r_flat))
    relative_err = l2_diff / (l2_ref + 1e-12)

    c_rows, r_rows = _rows(c_flat, c_shape), _rows(r_flat, r_shape)
    top5_hits = top1_hits = 0
    for cr, rr in zip(c_rows, r_rows):
        k = min(5, len(rr))
        if set(_top_k(cr, k)) == set(_top_k(rr, k)):
            top5_hits += 1
        if _top_k(cr, 1) == _top_k(rr, 1):
            top1_hits += 1
    rows = len(r_rows)
    top5_agreement = top5_hits / rows
    top1_agreement = top1_hits / rows

    if max_abs > atol:
        reasons.append(f"max_abs {max_abs:.6g} exceeds atol {atol:.6g}")
    if relative_err > rtol:
        reasons.append(f"relative_err {relative_err:.6g} exceeds rtol {rtol:.6g}")
    if top5_agreement < top5_min:
        reasons.append(f"top5_agreement {top5_agreement:.3f} below {top5_min:.3f}")

    return ComparisonResult(
        shape=c_shape, n_elements=len(c_flat), max_abs=max_abs, mean_abs=mean_abs,
        relative_err=relative_err, top5_agreement=top5_agreement,
        top1_agreement=top1_agreement, rows_compared=rows,
        passed=not reasons, reasons=reasons, atol=atol, rtol=rtol, top5_min=top5_min)


# Friendly alias.
compare = compare_logits


_NPY_DTYPES = {
    "<f4": ("f", 4), "<f8": ("d", 8), "<i4": ("i", 4), "<i8": ("q", 8),
    "|u1": ("B", 1), "<u4": ("I", 4), "<u2": ("H", 2),
}


def load_npy(path: str | Path) -> Any:
    """Load a little-endian C-order .npy (v1/v2) into nested lists. No numpy needed."""
    data = Path(path).read_bytes()
    if len(data) < 10 or data[:6] != b"\x93NUMPY":
        raise ValueError(f"{path}: not a .npy file")
    major = data[6]
    if major == 1:
        header_len = struct.unpack("<H", data[8:10])[0]
        header_at = 10
    elif major in (2, 3):
        header_len = struct.unpack("<I", data[8:12])[0]
        header_at = 12
    else:
        raise ValueError(f"{path}: unsupported .npy version {major}")
    header = ast.literal_eval(data[header_at:header_at + header_len].decode("latin1").strip())
    if header.get("fortran_order"):
        raise ValueError(f"{path}: Fortran-order arrays are not supported")
    descr = header["descr"]
    if descr not in _NPY_DTYPES:
        raise ValueError(f"{path}: unsupported dtype {descr!r}")
    fmt, itemsize = _NPY_DTYPES[descr]
    shape = tuple(header["shape"])
    count = math.prod(shape) if shape else 1
    start = header_at + header_len
    need = count * itemsize
    if len(data) < start + need:
        raise ValueError(f"{path}: truncated payload ({len(data) - start} of {need} bytes)")
    values = list(struct.unpack(f"<{count}{fmt}", data[start:start + need]))

    def nest(vals: Iterator[float], dims: tuple[int, ...]) -> Any:
        if not dims:
            return next(vals)
        return [nest(vals, dims[1:]) for _ in range(dims[0])]

    return nest(iter(values), shape)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare candidate logits vs a golden .npy reference")
    ap.add_argument("candidate")
    ap.add_argument("reference")
    ap.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    ap.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    ap.add_argument("--top5-min", type=float, default=DEFAULT_TOP5_MIN)
    ap.add_argument("--json", dest="json_out", default=None,
                    help="also write the full result dict as JSON to this path")
    args = ap.parse_args(list(argv) if argv is not None else None)

    result = compare_logits(load_npy(args.candidate), load_npy(args.reference),
                            atol=args.atol, rtol=args.rtol, top5_min=args.top5_min)
    print(f"shape={result.shape} n={result.n_elements} rows={result.rows_compared}")
    print(f"max_abs={result.max_abs:.8g} mean_abs={result.mean_abs:.8g} "
          f"relative_err={result.relative_err:.8g}")
    print(f"top5_agreement={result.top5_agreement:.4f} top1_agreement={result.top1_agreement:.4f}")
    print("PASS" if result.passed else "FAIL: " + "; ".join(result.reasons))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
