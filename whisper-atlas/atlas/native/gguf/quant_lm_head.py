"""Quantised LM-head projection with a top-k logit pre-filter (ATLAS3-026).

The LM head multiplies the final hidden state by the vocabulary matrix to get
one logit per token. The matrix is stored as Q8_0 blocks (per-block f32 scale
and int8 quants, 32 weights per block), so the head never materialises a full
float copy of the matrix.

* ``logits(h)`` computes every logit exactly.
* ``top_k(h, k)`` returns the k best token ids, values and softmax
  probabilities, sorted best-first. Ties break toward the lower token id.
* ``top_k_candidates(h, k, candidates)`` restricts the search to a candidate id
  set, such as tokens allowed by a grammar or a stop list, and returns the
  same values as ``top_k`` would for those ids.

Only the rows that are actually needed are dequantised, so the candidate path
costs proportionally less than a full projection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

QK8_0 = 32


class LMHeadError(ValueError):
    """Raised for shape, dtype or range problems."""


@dataclass(frozen=True)
class TopK:
    ids: np.ndarray        # int64, best first
    logits: np.ndarray     # float32, matching ids
    probs: np.ndarray      # float64 softmax of the k logits over the scored pool
                           # (full vocabulary for top_k, the candidate set for top_k_candidates)


class QuantLMHead:
    def __init__(self, scales: np.ndarray, quants: np.ndarray, vocab: int, dim: int) -> None:
        if dim % QK8_0 != 0:
            raise LMHeadError(f"hidden dim {dim} is not a multiple of {QK8_0}")
        if vocab <= 0:
            raise LMHeadError("vocab must be positive")
        blocks_per_row = dim // QK8_0
        s = np.ascontiguousarray(scales, dtype=np.float32)
        q = np.ascontiguousarray(quants, dtype=np.int8)
        if s.size != vocab * blocks_per_row:
            raise LMHeadError(f"scales has {s.size} entries, expected {vocab * blocks_per_row}")
        if q.size != vocab * dim:
            raise LMHeadError(f"quants has {q.size} entries, expected {vocab * dim}")
        self.vocab = vocab
        self.dim = dim
        self._scales = s.reshape(vocab, blocks_per_row)
        self._quants = q.reshape(vocab, blocks_per_row, QK8_0)

    def _rows_dense(self, row_ids: np.ndarray) -> np.ndarray:
        """Dequantised float32 weights for the requested rows only."""
        sc = self._scales[row_ids]                       # (n, blocks)
        qu = self._quants[row_ids].astype(np.float32)    # (n, blocks, 32)
        return (sc[:, :, None] * qu).reshape(len(row_ids), self.dim)

    def _check_hidden(self, h: np.ndarray) -> np.ndarray:
        hv = np.ascontiguousarray(h, dtype=np.float32).reshape(-1)
        if hv.size != self.dim:
            raise LMHeadError(f"hidden state has {hv.size} values, expected {self.dim}")
        if not np.all(np.isfinite(hv)):
            raise LMHeadError("hidden state contains NaN or infinity")
        return hv

    def logits(self, h: np.ndarray) -> np.ndarray:
        hv = self._check_hidden(h)
        return self._rows_dense(np.arange(self.vocab)) @ hv

    def top_k(self, h: np.ndarray, k: int) -> TopK:
        if not 1 <= k <= self.vocab:
            raise LMHeadError(f"k={k} outside 1..{self.vocab}")
        return self._select(self.logits(h), np.arange(self.vocab), k)

    def top_k_candidates(self, h: np.ndarray, k: int, candidates: Iterable[int]) -> TopK:
        ids = np.fromiter((int(c) for c in candidates), dtype=np.int64)
        if ids.size == 0:
            raise LMHeadError("candidate set is empty")
        if ids.min() < 0 or ids.max() >= self.vocab:
            raise LMHeadError("candidate id outside vocabulary")
        ids = np.unique(ids)
        if not 1 <= k <= ids.size:
            raise LMHeadError(f"k={k} outside 1..{ids.size} candidates")
        hv = self._check_hidden(h)
        vals = self._rows_dense(ids) @ hv
        return self._select_from(vals, ids, k)

    def _select(self, vals: np.ndarray, ids: np.ndarray, k: int) -> TopK:
        return self._select_from(vals, ids, k, full_vocab_logits=vals)

    def _select_from(self, vals: np.ndarray, ids: np.ndarray, k: int,
                     full_vocab_logits: np.ndarray | None = None) -> TopK:
        # Sort by (-logit, id) so ties resolve to the lower token id.
        order = np.lexsort((ids, -vals))[:k]
        top_ids = ids[order].astype(np.int64)
        top_vals = vals[order].astype(np.float32)
        if full_vocab_logits is None:
            # Candidate path: softmax over the candidate set only.
            pool = vals.astype(np.float64)
        else:
            pool = full_vocab_logits.astype(np.float64)
        shifted = pool - pool.max()
        denom = np.exp(shifted).sum()
        probs = np.exp(top_vals.astype(np.float64) - pool.max()) / denom
        return TopK(ids=top_ids, logits=top_vals, probs=probs)


def from_dense(weights: np.ndarray) -> QuantLMHead:
    """Quantise a float matrix ``(vocab, dim)`` to Q8_0 and build the head. Test helper."""
    w = np.asarray(weights, dtype=np.float32)
    vocab, dim = w.shape
    if dim % QK8_0:
        raise LMHeadError(f"hidden dim {dim} is not a multiple of {QK8_0}")
    blocks = w.reshape(vocab, dim // QK8_0, QK8_0)
    amax = np.abs(blocks).max(axis=2)
    scales = np.where(amax > 0, amax / 127.0, 0.0).astype(np.float32)
    safe = np.where(scales > 0, scales, 1.0)
    quants = np.clip(np.round(blocks / safe[:, :, None]), -128, 127).astype(np.int8)
    return QuantLMHead(scales.reshape(-1), quants.reshape(-1), vocab, dim)
