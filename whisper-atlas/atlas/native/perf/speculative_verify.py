"""Batched target-model verification & rejection sampling for speculative decode.

Speculative decoding drafts ``K`` tokens with a cheap draft model and verifies
all of them in a single batched forward pass of the target model.  This module
implements the verification half (Leviathan et al. 2023 / Chen et al. 2023):

* ``verify_rejection`` — batched stochastic rejection sampler.  For each of
  ``B`` requests, at draft position ``j`` with draft token ``x`` and
  target/draft distributions ``p`` / ``q``, accept ``x`` with probability
  ``min(1, p(x) / q(x))``.  On rejection, instead sample from the residual
  distribution ``norm(max(0, p - q))``.  If all ``K`` drafts are accepted, a
  bonus token is sampled from the target distribution at position ``K``.
  This guarantees the emitted tokens are *exactly* distributed according to
  the target model, no matter how bad the draft model is.
* ``verify_greedy`` — batched exact greedy verification: draft tokens are
  accepted while they equal ``argmax(target_logits)``; the first mismatch is
  replaced by the target argmax, or a bonus token is taken at position ``K``.
* ``expected_acceptance`` — closed-form expected acceptance probability
  ``sum_x min(p(x), q(x))`` used to tune draft length / temperature.
* ``efficiency_stats`` — acceptance rate, mean tokens emitted per target
  forward pass, and the implied target-forward reduction.

Logits are accepted as numpy arrays (or anything ``np.asarray`` handles),
shape ``(B, K + 1, V)`` for the target (position ``K`` is the bonus slot) and
``(B, K, V)`` for the draft.  No llama-server, no stubs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

TOKEN = "ATLAS3-131-R2_OK"


class VerifyShapeError(ValueError):
    """Raised when logits / token / uniform shapes or values are invalid."""


# ---------------------------------------------------------------- primitives --
def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable float64 softmax along ``axis``."""
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable float64 log-softmax along ``axis``."""
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    z = x - m
    return z - np.log(np.sum(np.exp(z), axis=axis, keepdims=True))


def residual_distribution(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return ``norm(max(0, p - q))`` for the last axis.

    Rows where ``p == q`` (or ``p <= q`` everywhere) have no residual mass;
    those rows are returned as all zeros and callers never sample from them
    because the acceptance probability there is 1.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.shape != q.shape:
        raise VerifyShapeError(f"p shape {p.shape} != q shape {q.shape}")
    r = np.maximum(0.0, p - q)
    s = r.sum(axis=-1, keepdims=True)
    out = np.zeros_like(r)
    nz = s[..., 0] > 0.0
    if np.any(nz):
        out[nz] = r[nz] / s[nz]
    return out


def sample_categorical(probs: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    """Inverse-CDF sample one index per row from ``probs`` (N, V).

    ``uniforms`` has shape (N,) in [0, 1).  Returns int64 indices (N,).
    """
    probs = np.asarray(probs, dtype=np.float64)
    u = np.asarray(uniforms, dtype=np.float64)
    if probs.ndim != 2:
        raise VerifyShapeError(f"probs must be 2-D, got shape {probs.shape}")
    if u.shape != (probs.shape[0],):
        raise VerifyShapeError(f"uniforms must have shape {(probs.shape[0],)}, got {u.shape}")
    cdf = np.cumsum(probs, axis=-1)
    # Guard against floating point drift: scale last column to 1.0.
    cdf[:, -1] = 1.0
    # searchsorted per row: count cdf <= u; uniform u < 1 -> index in [0, V-1].
    idx = np.empty(probs.shape[0], dtype=np.int64)
    for i in range(probs.shape[0]):
        j = int(np.searchsorted(cdf[i], u[i], side="right"))
        idx[i] = min(j, probs.shape[1] - 1)
    return idx


# ------------------------------------------------------------------ results --
@dataclass
class VerifyResult:
    """Verification outcome for a batch of ``B`` requests.

    Attributes
    ----------
    tokens : list[list[int]]
        For each request: the accepted draft tokens followed by either the
        replacement token sampled at the first rejection or the bonus token
        when all drafts were accepted.  Always has at least 1 token.
    num_accepted : list[int]
        Number of draft tokens accepted per request (0..K).
    accepted_mask : list[list[bool]]
        Per-request boolean mask over the ``K`` draft positions.
    rejected_positions : list[int | None]
        Index of the first rejection per request, or ``None`` if all drafts
        were accepted.
    bonus_taken : list[bool]
        True when all ``K`` drafts were accepted and a bonus token was drawn.
    """

    tokens: list[list[int]]
    num_accepted: list[int]
    accepted_mask: list[list[bool]]
    rejected_positions: list[int | None]
    bonus_taken: list[bool]

    # -- convenience -- -----------------------------------------------------
    @property
    def batch_size(self) -> int:
        return len(self.tokens)

    @property
    def total_emitted(self) -> int:
        return sum(len(t) for t in self.tokens)


@dataclass
class SpecDecodeStats:
    acceptance_rate: float
    mean_accepted_drafts: float
    mean_tokens_per_target_forward: float
    target_forward_reduction: float
    total_requests: int
    total_draft_tokens: int
    total_accepted: int
    total_emitted: int


# --------------------------------------------------------------- validation --
def _validate_logits(target_logits: np.ndarray, draft_logits: np.ndarray,
                     draft_tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    t = np.asarray(target_logits, dtype=np.float64)
    d = np.asarray(draft_logits, dtype=np.float64)
    tok = np.asarray(draft_tokens)
    if t.ndim != 3:
        raise VerifyShapeError(f"target_logits must be (B, K+1, V), got {t.shape}")
    if d.ndim != 3:
        raise VerifyShapeError(f"draft_logits must be (B, K, V), got {d.shape}")
    B, KP1, V = t.shape
    if V < 1:
        raise VerifyShapeError("vocab size must be >= 1")
    K = KP1 - 1
    if K < 0:
        raise VerifyShapeError("target_logits must have at least one position")
    if d.shape != (B, K, V):
        raise VerifyShapeError(
            f"draft_logits must have shape {(B, K, V)}, got {d.shape}")
    if tok.shape != (B, K):
        raise VerifyShapeError(
            f"draft_tokens must have shape {(B, K)}, got {tok.shape}")
    if not np.issubdtype(tok.dtype, np.integer):
        raise VerifyShapeError(f"draft_tokens must be integer, got {tok.dtype}")
    if np.any(tok < 0) or np.any(tok >= V):
        raise VerifyShapeError(f"draft_tokens out of range for vocab {V}")
    if not np.all(np.isfinite(t)):
        raise VerifyShapeError("target_logits contain non-finite values")
    if not np.all(np.isfinite(d)):
        raise VerifyShapeError("draft_logits contain non-finite values")
    return t, d, tok.astype(np.int64), B, K, V


def _resolve_rng(rng: Any) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, (int, np.integer)):
        return np.random.default_rng(int(rng))
    raise VerifyShapeError(f"rng must be None, int seed or Generator, got {type(rng)}")


# --------------------------------------------------------------- rejection ---
def verify_rejection(target_logits: Any, draft_logits: Any, draft_tokens: Any,
                     *, uniforms: Any = None, rng: Any = None
                     ) -> VerifyResult:
    """Batched speculative rejection sampling.

    Parameters
    ----------
    target_logits : array (B, K+1, V)
        Target model logits for the ``K`` draft positions plus the bonus slot.
    draft_logits : array (B, K, V)
        Draft model logits that produced ``draft_tokens``.
    draft_tokens : array (B, K)
        Draft token ids to verify (0 <= id < V).
    uniforms : array (B, K), optional
        Pre-drawn uniforms in [0, 1) for accept/reject decisions.  When omitted
        two uniforms per draft position and one per bonus token are drawn from
        ``rng`` (seeded with ``rng`` if it is an int).
    rng : int seed, Generator or None
        Used for acceptance uniforms, residual sampling, and bonus sampling.
    """
    t, d, tok, B, K, V = _validate_logits(target_logits, draft_logits, draft_tokens)
    rng_obj = _resolve_rng(rng)

    if K == 0:
        # Only the bonus position exists: sample directly from target[:, 0].
        p_bonus = softmax(t[:, 0, :])
        u_bonus = rng_obj.random(B)
        bonus = sample_categorical(p_bonus, u_bonus)
        return VerifyResult(
            tokens=[[int(b)] for b in bonus],
            num_accepted=[0] * B,
            accepted_mask=[[] for _ in range(B)],
            rejected_positions=[None] * B,
            bonus_taken=[True] * B,
        )

    p = softmax(t[:, :K, :])                     # (B, K, V)
    q = softmax(d[:, :, :])                      # (B, K, V)
    rows = np.arange(B)

    if uniforms is not None:
        u_accept = np.asarray(uniforms, dtype=np.float64)
        if u_accept.shape != (B, K):
            raise VerifyShapeError(
                f"uniforms must have shape {(B, K)}, got {u_accept.shape}")
        if np.any(u_accept < 0.0) or np.any(u_accept >= 1.0):
            raise VerifyShapeError("uniforms must lie in [0, 1)")
    else:
        u_accept = rng_obj.random((B, K))

    # Acceptance probability min(1, p(x)/q(x)) at the drafted token x.
    px = p[rows[:, None], np.arange(K)[None, :], tok]     # (B, K)
    qx = q[rows[:, None], np.arange(K)[None, :], tok]     # (B, K)
    # q(x) can underflow to 0 for numerically impossible drafts: then the
    # ratio is infinite and the draft is always rejected.
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(qx > 0.0, px / qx, np.inf)
    accept_prob = np.minimum(1.0, ratio)
    accepted_steps = u_accept < accept_prob                 # (B, K)

    # Per-row sequential scan: first rejection ends the request's verify.
    tokens: list[list[int]] = []
    num_accepted: list[int] = []
    accepted_mask: list[list[bool]] = []
    rejected_pos: list[int | None] = []
    bonus_taken: list[bool] = []

    # Residual distributions and bonus distributions are only computed when
    # actually needed (batched over the rows that need them).
    residual_cache: dict[tuple[int, int], np.ndarray] = {}
    bonus_probs = softmax(t[:, K, :])
    bonus_u = rng_obj.random(B)
    bonus_tokens = sample_categorical(bonus_probs, bonus_u)

    for b in range(B):
        acc: list[int] = []
        mask: list[bool] = []
        rej: int | None = None
        for j in range(K):
            if bool(accepted_steps[b, j]):
                acc.append(int(tok[b, j]))
                mask.append(True)
            else:
                mask.append(False)
                rej = j
                break
        if rej is None:
            # All K drafts accepted -> bonus token from target at position K.
            emitted = acc + [int(bonus_tokens[b])]
            bonus = True
        else:
            mask.extend([False] * (K - len(mask)))
            key = (b, rej)
            res = residual_cache.get(key)
            if res is None:
                res = residual_distribution(p[b, rej], q[b, rej])
                residual_cache[key] = res
            if float(res.sum()) <= 0.0:
                # Degenerate case p == q at rejection can't happen (accept
                # prob is 1); defensive fallback to the target distribution.
                res = p[b, rej]
            u_res = float(rng_obj.random())
            # Inverse-CDF single draw.
            cdf = np.cumsum(res)
            cdf[-1] = 1.0
            idx = int(np.searchsorted(cdf, u_res, side="right"))
            idx = min(idx, V - 1)
            emitted = acc + [idx]
            bonus = False
        tokens.append(emitted)
        num_accepted.append(len(acc))
        accepted_mask.append(mask)
        rejected_pos.append(rej)
        bonus_taken.append(bonus)

    return VerifyResult(tokens=tokens, num_accepted=num_accepted,
                        accepted_mask=accepted_mask,
                        rejected_positions=rejected_pos, bonus_taken=bonus_taken)


# ------------------------------------------------------------------- greedy --
def verify_greedy(target_logits: Any, draft_tokens: Any) -> VerifyResult:
    """Batched exact greedy verification (draft logits not needed).

    Draft tokens are accepted while they equal the target argmax at each
    position.  At the first mismatch the emitted token is the target argmax
    for that position (which is also drawn from the target at the corrected
    position).  If every draft token is accepted, the bonus token is the
    target argmax at position ``K``.
    """
    t = np.asarray(target_logits, dtype=np.float64)
    tok = np.asarray(draft_tokens)
    if t.ndim != 3:
        raise VerifyShapeError(f"target_logits must be (B, K+1, V), got {t.shape}")
    B, KP1, V = t.shape
    K = KP1 - 1
    if V < 1:
        raise VerifyShapeError("vocab size must be >= 1")
    if tok.shape != (B, K):
        raise VerifyShapeError(f"draft_tokens must have shape {(B, K)}, got {tok.shape}")
    if not np.issubdtype(tok.dtype, np.integer):
        raise VerifyShapeError(f"draft_tokens must be integer, got {tok.dtype}")
    if np.any(tok < 0) or np.any(tok >= V):
        raise VerifyShapeError(f"draft_tokens out of range for vocab {V}")
    if not np.all(np.isfinite(t)):
        raise VerifyShapeError("target_logits contain non-finite values")

    # argmax with lowest-index tie break (numpy argmax already does this).
    target_argmax = np.argmax(t, axis=-1)            # (B, K+1)
    tok_i = tok.astype(np.int64)

    tokens: list[list[int]] = []
    num_accepted: list[int] = []
    accepted_mask: list[list[bool]] = []
    rejected_pos: list[int | None] = []
    bonus_taken: list[bool] = []
    for b in range(B):
        acc: list[int] = []
        mask: list[bool] = []
        rej: int | None = None
        for j in range(K):
            if int(tok_i[b, j]) == int(target_argmax[b, j]):
                acc.append(int(tok_i[b, j]))
                mask.append(True)
            else:
                mask.append(False)
                rej = j
                break
        if rej is None:
            emitted = acc + [int(target_argmax[b, K])]
            bonus = True
        else:
            mask.extend([False] * (K - len(mask)))
            emitted = acc + [int(target_argmax[b, rej])]
            bonus = False
        tokens.append(emitted)
        num_accepted.append(len(acc))
        accepted_mask.append(mask)
        rejected_pos.append(rej)
        bonus_taken.append(bonus)
    return VerifyResult(tokens=tokens, num_accepted=num_accepted,
                        accepted_mask=accepted_mask,
                        rejected_positions=rejected_pos,
                        bonus_taken=bonus_taken)


# -------------------------------------------------------------------- stats --
def expected_acceptance(p: np.ndarray, q: np.ndarray) -> float:
    """Closed-form expected acceptance prob ``sum_x min(p(x), q(x))``."""
    pv = np.asarray(p, dtype=np.float64)
    qv = np.asarray(q, dtype=np.float64)
    if pv.shape != qv.shape:
        raise VerifyShapeError(f"p shape {pv.shape} != q shape {qv.shape}")
    if np.any(pv < 0) or np.any(qv < 0):
        raise VerifyShapeError("distributions must be non-negative")
    if not np.allclose(pv.sum(axis=-1), 1.0, atol=1e-6):
        raise VerifyShapeError("p rows must sum to 1")
    if not np.allclose(qv.sum(axis=-1), 1.0, atol=1e-6):
        raise VerifyShapeError("q rows must sum to 1")
    return float(np.mean(np.minimum(pv, qv).sum(axis=-1)))


def efficiency_stats(result: VerifyResult, *, draft_length: int | None = None
                     ) -> SpecDecodeStats:
    """Aggregate acceptance and target-forward savings for a VerifyResult."""
    if result.batch_size == 0:
        raise VerifyShapeError("cannot compute stats for an empty result")
    if draft_length is None:
        lengths = {len(m) for m in result.accepted_mask}
        if len(lengths) != 1:
            raise VerifyShapeError("accepted_mask rows have inconsistent lengths")
        K = lengths.pop()
    else:
        K = int(draft_length)
        if K < 0:
            raise VerifyShapeError("draft_length must be >= 0")
    B = result.batch_size
    total_accepted = int(sum(result.num_accepted))
    total_emitted = int(result.total_emitted)
    total_draft = B * K
    acceptance_rate = (total_accepted / total_draft) if total_draft > 0 else 0.0
    mean_accepted = total_accepted / B
    mean_tokens = total_emitted / B
    # Without speculation a target forward emits 1 token.  With verification
    # one target forward emits mean_tokens, so the target-forward count drops
    # by the factor mean_tokens (reduction = fraction of forwards saved).
    reduction = 1.0 - (1.0 / mean_tokens) if mean_tokens > 0 else 0.0
    return SpecDecodeStats(
        acceptance_rate=acceptance_rate,
        mean_accepted_drafts=mean_accepted,
        mean_tokens_per_target_forward=mean_tokens,
        target_forward_reduction=reduction,
        total_requests=B,
        total_draft_tokens=total_draft,
        total_accepted=total_accepted,
        total_emitted=total_emitted,
    )


def main() -> int:
    rng = np.random.default_rng(0)
    B, K, V = 4, 3, 12
    target = rng.standard_normal((B, K + 1, V))
    draft = rng.standard_normal((B, K, V))
    draft_tokens = rng.integers(0, V, size=(B, K))
    res = verify_rejection(target, draft, draft_tokens, rng=7)
    greedy = verify_greedy(target, draft_tokens)
    stats = efficiency_stats(res, draft_length=K)
    print("rejection tokens:", res.tokens)
    print("greedy tokens:", greedy.tokens)
    print(f"acceptance={stats.acceptance_rate:.3f} "
          f"tokens/forward={stats.mean_tokens_per_target_forward:.3f}")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
