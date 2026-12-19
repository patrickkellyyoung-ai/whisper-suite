"""Layer-by-layer logit and activation diff debugger (ATLAS3-077).

Compares a candidate forward pass (the native ATLAS runtime) against a
reference forward pass (PyTorch or GGUF) layer by layer, and reports where
the two first disagree.

Inputs are dicts of layer-name -> activation array, in execution order:
``layers = {"layer.0": arr, "layer.1": arr, ...}``, plus a final logits array.

* ``diff_layers`` returns per-layer stats (max abs, mean abs, relative L2).
* ``first_divergence`` returns the first layer whose max abs diff exceeds
  the tolerance, or None.
* ``diff_logits`` returns max abs diff, top-1 agreement, top-k overlap and
  KL(reference || candidate) over the softmax distributions.
* ``report`` combines these into one dict suitable for a JSON debug log.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np


class DiffError(ValueError):
    """Raised when the two traces cannot be compared."""


def _as_f64(a) -> np.ndarray:
    return np.asarray(a, dtype=np.float64)


def diff_layers(ref: Mapping[str, np.ndarray], cand: Mapping[str, np.ndarray],
                order: Sequence[str] | None = None) -> list[dict]:
    """Per-layer comparison in execution order. Both traces must have the same layer names."""
    names = list(order) if order is not None else list(ref.keys())
    if set(names) != set(ref.keys()) or set(names) != set(cand.keys()):
        raise DiffError("reference and candidate must have the same layer names")
    out = []
    for name in names:
        r = _as_f64(ref[name])
        c = _as_f64(cand[name])
        if r.shape != c.shape:
            raise DiffError(f"shape mismatch at {name!r}: {r.shape} vs {c.shape}")
        err = np.abs(r - c)
        denom = float(np.linalg.norm(r))
        rel = float(np.linalg.norm(r - c) / denom) if denom > 0 else float(np.linalg.norm(c - r))
        out.append({
            "layer": name,
            "max_abs": float(err.max()) if err.size else 0.0,
            "mean_abs": float(err.mean()) if err.size else 0.0,
            "rel_l2": rel,
        })
    return out


def first_divergence(stats: Sequence[dict], tol: float) -> str | None:
    """Name of the first layer whose max abs diff exceeds ``tol``, or None."""
    if tol < 0:
        raise DiffError("tol must be non-negative")
    for s in stats:
        if s["max_abs"] > tol:
            return s["layer"]
    return None


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


def diff_logits(ref: np.ndarray, cand: np.ndarray, k: int | None = None) -> dict:
    r = _as_f64(ref).reshape(-1)
    c = _as_f64(cand).reshape(-1)
    if r.shape != c.shape:
        raise DiffError(f"logit shape mismatch: {r.shape} vs {c.shape}")
    if r.size == 0:
        raise DiffError("empty logits")
    if k is None:
        k = min(5, r.size)
    if not 1 <= k <= r.size:
        raise DiffError("k must be between 1 and the vocabulary size")
    p = _softmax(r)
    q = _softmax(c)
    eps = 1e-300
    kl = float(np.sum(p * (np.log(p + eps) - np.log(q + eps))))
    top_r = set(np.argsort(-r)[:k].tolist())
    top_c = set(np.argsort(-c)[:k].tolist())
    return {
        "max_abs": float(np.abs(r - c).max()),
        "top1_match": bool(int(np.argmax(r)) == int(np.argmax(c))),
        "topk_overlap": len(top_r & top_c) / k,
        "kl_ref_cand": max(kl, 0.0),
    }


def report(ref_layers: Mapping[str, np.ndarray], cand_layers: Mapping[str, np.ndarray],
           ref_logits: np.ndarray, cand_logits: np.ndarray,
           tol: float = 1e-3, k: int | None = None,
           order: Sequence[str] | None = None) -> dict:
    stats = diff_layers(ref_layers, cand_layers, order)
    first = first_divergence(stats, tol)
    logits = diff_logits(ref_logits, cand_logits, k=k)
    return {
        "tol": tol,
        "first_divergent_layer": first,
        "layers": stats,
        "logits": logits,
        "agree": first is None and logits["top1_match"] and logits["max_abs"] <= tol,
    }
