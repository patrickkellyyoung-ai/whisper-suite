"""Self-speculative early-exit / layer-skip draft generator (ATLAS3-132-R2).

Self-speculation drafts tokens by running only the first ``L`` layers of the
target model (layer skipping) and reading logits from an exit head or the
normal LM head applied to the shallow hidden state. Because the draft model is
literally a prefix of the target model, no second set of weights has to be
resident in VRAM: the same KV cache and the same weights serve draft and
verification.

This module provides:

* ``LayerSkipModel`` - a thin explicit interface over embed / layer stack /
  LM head (with optional per-depth exit heads) that counts layer evaluations.
* ``EarlyExitDrafter`` - autoregressive greedy or sampled draft generation that
  executes exactly the configured prefix depth (or stops adaptively at the
  first candidate exit layer whose top-1/top-2 probability margin is confident
  enough), records per-token log-probabilities and margins for downstream
  rejection sampling, and reports how many layer evaluations were saved.
* ``sample_token`` / ``softmax_logprobs`` - numerically stable helpers shared by
  the drafter and its tests.

The implementation is pure numpy and deterministic given an injected RNG.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np


class EarlyExitError(ValueError):
    """Raised for invalid configurations, inputs or model shapes."""


# ---- sampling / probability helpers ------------------------------------------

def softmax_logprobs(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Return log-softmax of ``logits`` without overflow."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.size == 0:
        raise EarlyExitError("logits must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise EarlyExitError("logits contain non-finite values")
    shifted = arr - np.max(arr, axis=axis, keepdims=True)
    log_z = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - log_z


def softmax_probs(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Return probabilities of ``logits``."""
    return np.exp(softmax_logprobs(logits, axis=axis))


def top2_margin(probs: np.ndarray) -> np.ndarray:
    """Return top-1 minus top-2 probability over the last axis (0 for V=1)."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim == 0 or arr.shape[-1] == 0:
        raise EarlyExitError("probs must have a non-empty vocabulary axis")
    if arr.shape[-1] == 1:
        return np.ones(arr.shape[:-1], dtype=np.float64)
    part = np.partition(arr, -2, axis=-1)
    return part[..., -1] - part[..., -2]


def sample_token(logits: np.ndarray, temperature: float = 0.0, top_k: int = 0,
                 rng: Optional[np.random.Generator] = None) -> tuple[int, float]:
    """Sample one token id from 1-D ``logits``; return ``(token, logprob)``.

    ``temperature == 0`` is greedy (argmax of the unmodified logits). ``top_k``
    restricts sampling to the ``k`` highest logits before applying temperature.
    The returned log-probability is computed under the actual sampling
    distribution (so for greedy sampling it is the log-softmax of the full
    distribution at the chosen token, not 0).
    """
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise EarlyExitError("logits must be a non-empty 1-D vector")
    if not np.all(np.isfinite(arr)):
        raise EarlyExitError("logits contain non-finite values")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature < 0:
        raise EarlyExitError("temperature must be a non-negative number")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise EarlyExitError("top_k must be a non-negative integer")
    if top_k > arr.size:
        raise EarlyExitError("top_k cannot exceed the vocabulary size")

    if temperature == 0 or arr.size == 1:
        token = int(np.argmax(arr))
        if arr.size == 1:
            return token, 0.0
        return token, float(softmax_logprobs(arr)[token])

    if rng is None:
        raise EarlyExitError("an RNG is required for non-greedy sampling")
    if 0 < top_k < arr.size:
        # Sample over the top-k subset directly (no -inf masking needed).
        keep_idx = np.argsort(arr)[-top_k:]
        sub = arr[keep_idx] / float(temperature)
        probs = softmax_probs(sub)
        pick = int(rng.choice(keep_idx.size, p=probs))
        token = int(keep_idx[pick])
        return token, float(np.log(probs[pick]))
    probs = softmax_probs(arr / float(temperature))
    token = int(rng.choice(arr.size, p=probs))
    return token, float(np.log(probs[token]))


# ---- configuration -----------------------------------------------------------

@dataclass
class EarlyExitConfig:
    """Configuration for :class:`EarlyExitDrafter`."""

    exit_layer: int = 1
    max_draft_tokens: int = 8
    temperature: float = 0.0
    top_k: int = 0
    candidate_exit_layers: tuple[int, ...] = ()
    margin_threshold: Optional[float] = None

    def __post_init__(self) -> None:
        if isinstance(self.exit_layer, bool) or not isinstance(self.exit_layer, int) or self.exit_layer < 1:
            raise EarlyExitError("exit_layer must be a positive integer")
        if isinstance(self.max_draft_tokens, bool) or not isinstance(self.max_draft_tokens, int) \
                or self.max_draft_tokens < 0:
            raise EarlyExitError("max_draft_tokens must be a non-negative integer")
        if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)) \
                or self.temperature < 0:
            raise EarlyExitError("temperature must be a non-negative number")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k < 0:
            raise EarlyExitError("top_k must be a non-negative integer")
        layers = tuple(int(x) for x in self.candidate_exit_layers)
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in self.candidate_exit_layers):
            raise EarlyExitError("candidate_exit_layers must contain positive integers")
        object.__setattr__(self, "candidate_exit_layers", layers)
        if self.margin_threshold is not None:
            if isinstance(self.margin_threshold, bool) or not isinstance(self.margin_threshold, (int, float)):
                raise EarlyExitError("margin_threshold must be a number or None")
            if not (0.0 <= float(self.margin_threshold) <= 1.0):
                raise EarlyExitError("margin_threshold must lie in [0, 1]")
            if not layers:
                raise EarlyExitError("adaptive exit needs at least one candidate exit layer")

    @property
    def adaptive(self) -> bool:
        """True when adaptive exit-layer selection is enabled."""
        return self.margin_threshold is not None


# ---- model interface ---------------------------------------------------------

class LayerSkipModel:
    """Explicit layer-stack model interface used by the early-exit drafter.

    ``embed_fn(token_ids [B, T] -> hidden [B, T, D])``, ``layers`` is a list of
    callables each mapping ``[B, T, D] -> [B, T, D]`` (pre-norm/residual blocks
    or simple transforms), and ``lm_head_fn(hidden [B, T, D] -> logits
    [B, T, V])``. Optional ``exit_heads`` maps a layer count (1-based, i.e. "run
    this many layers") to an alternative head so shallow exits can use trained
    early-exit heads instead of the final LM head.
    """

    def __init__(self, embed_fn: Callable[[np.ndarray], np.ndarray],
                 layers: Sequence[Callable[[np.ndarray], np.ndarray]],
                 lm_head_fn: Callable[[np.ndarray], np.ndarray],
                 exit_heads: Optional[dict[int, Callable[[np.ndarray], np.ndarray]]] = None,
                 depth: Optional[int] = None) -> None:
        if not callable(embed_fn) or not callable(lm_head_fn):
            raise EarlyExitError("embed_fn and lm_head_fn must be callable")
        self._embed_fn = embed_fn
        self._layers = list(layers)
        self._lm_head_fn = lm_head_fn
        self._exit_heads = dict(exit_heads or {})
        if not self._layers:
            raise EarlyExitError("model must have at least one layer")
        self._depth = len(self._layers) if depth is None else int(depth)
        if self._depth < 1:
            raise EarlyExitError("depth must be >= 1")
        for layer in self._layers:
            if not callable(layer):
                raise EarlyExitError("every layer must be callable")
        for k, head in self._exit_heads.items():
            if not callable(head):
                raise EarlyExitError("exit heads must be callable")
            if k < 1:
                raise EarlyExitError("exit head depths must be >= 1")
        self.layer_calls = 0
        self.head_calls = 0

    @property
    def depth(self) -> int:
        return self._depth

    def embed(self, token_ids: np.ndarray) -> np.ndarray:
        out = np.asarray(self._embed_fn(np.asarray(token_ids)), dtype=np.float64)
        if out.ndim != 3:
            raise EarlyExitError("embed_fn must return [B, T, D]")
        return out

    def run_layers(self, hidden: np.ndarray, n_layers: int) -> np.ndarray:
        """Run the first ``n_layers`` layers on ``hidden``."""
        if isinstance(n_layers, bool) or not isinstance(n_layers, int) or not (1 <= n_layers <= self._depth):
            raise EarlyExitError(f"n_layers must be in [1, {self._depth}]")
        h = hidden
        for i in range(n_layers):
            h = self._layers[i](h)
            self.layer_calls += 1
        return h

    def run_one_layer(self, hidden: np.ndarray, layer_index: int) -> np.ndarray:
        """Run layer ``layer_index`` (0-based) once on ``hidden``."""
        if not (0 <= layer_index < self._depth):
            raise EarlyExitError(f"layer_index must be in [0, {self._depth - 1}]")
        h = self._layers[layer_index](hidden)
        self.layer_calls += 1
        return h

    def head_logits(self, hidden: np.ndarray, exit_depth: int) -> np.ndarray:
        """Return logits from the head appropriate for ``exit_depth`` layers."""
        if isinstance(exit_depth, bool) or not isinstance(exit_depth, int) or not (1 <= exit_depth <= self._depth):
            raise EarlyExitError(f"exit_depth must be in [1, {self._depth}]")
        head = self._exit_heads.get(exit_depth, self._lm_head_fn)
        out = np.asarray(head(hidden), dtype=np.float64)
        self.head_calls += 1
        if out.ndim != 3:
            raise EarlyExitError("head must return [B, T, V]")
        return out


# ---- results -----------------------------------------------------------------

@dataclass
class DraftResult:
    """Result of one batched draft-generation call."""

    tokens: np.ndarray                       # [B, n_draft] int64
    logprobs: np.ndarray                     # [B, n_draft] float64 of sampled tokens
    margins: np.ndarray                      # [B, n_draft] float64 top1-top2 margin at sample time
    exit_layers: np.ndarray                  # [B] int64 layers executed for the prompt pass
    layers_executed: int                     # total layer-call count for this draft call
    layer_budget_full: int                   # layers that full-depth drafting would have called
    layer_savings_fraction: float            # 1 - layers_executed / layer_budget_full
    prompt_len: int

    @property
    def batch_size(self) -> int:
        return int(self.tokens.shape[0])

    @property
    def n_draft(self) -> int:
        return int(self.tokens.shape[1])

    def as_dict(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens.tolist(),
            "logprobs": self.logprobs.tolist(),
            "margins": self.margins.tolist(),
            "exit_layers": self.exit_layers.tolist(),
            "layers_executed": self.layers_executed,
            "layer_budget_full": self.layer_budget_full,
            "layer_savings_fraction": self.layer_savings_fraction,
            "prompt_len": self.prompt_len,
        }


# ---- drafter -----------------------------------------------------------------

class EarlyExitDrafter:
    """Generates draft tokens with a layer-skipped prefix of the target model."""

    def __init__(self, model: LayerSkipModel, config: Optional[EarlyExitConfig] = None,
                 rng: Optional[np.random.Generator] = None) -> None:
        if not isinstance(model, LayerSkipModel):
            raise EarlyExitError("model must be a LayerSkipModel")
        self.model = model
        self.config = config or EarlyExitConfig()
        if self.config.exit_layer > model.depth:
            raise EarlyExitError("exit_layer cannot exceed model depth")
        if self.config.adaptive and any(k > model.depth for k in self.config.candidate_exit_layers):
            raise EarlyExitError("candidate exit layer exceeds model depth")
        self.rng = rng

    def _prepare_prompt(self, prompt_ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(prompt_ids)
        if ids.ndim == 1:
            ids = ids[None, :]
        if ids.ndim != 2:
            raise EarlyExitError("prompt_ids must have shape [T] or [B, T]")
        if ids.shape[0] == 0 or ids.shape[1] == 0:
            raise EarlyExitError("prompt_ids must be non-empty")
        if not np.issubdtype(ids.dtype, np.integer):
            raise EarlyExitError("prompt_ids must be integers")
        if np.any(ids < 0):
            raise EarlyExitError("prompt_ids must be non-negative")
        return ids.astype(np.int64)

    def _select_exit_depth(self, prompt_hidden: np.ndarray) -> tuple[np.ndarray, int]:
        """Run the prefix layers; return ``(last_hidden [B, D], exit_depth)``.

        For a fixed schedule this executes exactly ``exit_layer`` layers. For the
        adaptive schedule layers are executed one at a time and after each
        candidate exit layer the last-position margin is checked; the first
        candidate where ALL batch rows have margin >= threshold is used. If no
        candidate qualifies, the deepest candidate (or full depth when it is
        shallower) is used. When the batch needs different depths, the maximum
        selected depth is used for all rows so the LSTM readout stays batched.
        """
        cfg = self.config
        if not cfg.adaptive:
            h = self.model.run_layers(prompt_hidden, cfg.exit_layer)
            return h[:, -1, :], cfg.exit_layer

        candidates = sorted(set(cfg.candidate_exit_layers))
        h = prompt_hidden
        last_checked = 0
        chosen = None
        for layer_idx in range(candidates[-1]):
            h = self.model.run_one_layer(h, layer_idx)
            depth = layer_idx + 1
            if depth in candidates:
                last_checked = depth
                probs = softmax_probs(self.model.head_logits(h[:, -1:, :], depth)[:, 0, :])
                margins = top2_margin(probs)
                if float(np.min(margins)) >= float(cfg.margin_threshold):
                    chosen = depth
                    break
        if chosen is None:
            # No candidate was confident enough: finish at the deepest candidate
            # that was evaluated (all candidates are <= depth, so h is valid).
            chosen = last_checked if last_checked else self.model.depth
        return h[:, -1, :], chosen

    def draft(self, prompt_ids: np.ndarray, n_draft: Optional[int] = None) -> DraftResult:
        """Generate draft tokens for a prompt (or a batch of prompts)."""
        ids = self._prepare_prompt(prompt_ids)
        cfg = self.config
        steps = cfg.max_draft_tokens if n_draft is None else n_draft
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise EarlyExitError("n_draft must be a non-negative integer")
        batch = ids.shape[0]
        prompt_len = ids.shape[1]
        vocab_checked = False

        tokens = np.empty((batch, steps), dtype=np.int64)
        logprobs = np.empty((batch, steps), dtype=np.float64)
        margins = np.empty((batch, steps), dtype=np.float64)

        start_layer_calls = self.model.layer_calls
        prompt_hidden = self.model.embed(ids)
        last_hidden, exit_depth = self._select_exit_depth(prompt_hidden)
        exit_layers = np.full((batch,), exit_depth, dtype=np.int64)

        seq_ids = ids.copy()
        steps_taken = 0
        for step in range(steps):
            logits = self.model.head_logits(last_hidden[:, None, :], exit_depth)[:, 0, :]
            probs = softmax_probs(logits)
            if not vocab_checked:
                vocab = logits.shape[-1]
                if cfg.top_k > vocab:
                    raise EarlyExitError("top_k cannot exceed the vocabulary size")
                vocab_checked = True
            next_tokens = np.empty((batch,), dtype=np.int64)
            for b in range(batch):
                tok, lp = sample_token(logits[b], cfg.temperature, cfg.top_k, self.rng)
                next_tokens[b] = tok
                tokens[b, step] = tok
                logprobs[b, step] = lp
                margins[b, step] = top2_margin(probs[b])
            seq_ids = np.concatenate([seq_ids, next_tokens[:, None]], axis=1)
            steps_taken += 1
            if step + 1 < steps:
                hidden = self.model.embed(seq_ids)
                hidden = self.model.run_layers(hidden, exit_depth)
                last_hidden = hidden[:, -1, :]

        layers_executed = self.model.layer_calls - start_layer_calls
        # Full-depth drafting would run every layer for the prompt pass plus one
        # layer pass per additional token.
        layer_budget_full = self.model.depth * (1 + max(steps - 1, 0))
        savings = 1.0 - (layers_executed / layer_budget_full) if layer_budget_full else 0.0
        return DraftResult(
            tokens=tokens[:, :steps_taken],
            logprobs=logprobs[:, :steps_taken],
            margins=margins[:, :steps_taken],
            exit_layers=exit_layers,
            layers_executed=int(layers_executed),
            layer_budget_full=int(layer_budget_full),
            layer_savings_fraction=float(savings),
            prompt_len=prompt_len,
        )


# ---- small model factories for self-tests / integration ----------------------

def make_random_layer_skip_model(vocab: int = 32, dim: int = 8, depth: int = 4,
                                 seed: int = 0,
                                 exit_heads: bool = True) -> LayerSkipModel:
    """Build a deterministic random layer-stack model (useful for tests/demos)."""
    if vocab < 2 or dim < 1 or depth < 1:
        raise EarlyExitError("vocab >= 2, dim >= 1 and depth >= 1 required")
    rng = np.random.default_rng(seed)
    table = rng.standard_normal((vocab, dim)) * 0.5
    mats = []
    for _ in range(depth):
        w = rng.standard_normal((dim, dim)) / np.sqrt(dim)
        mats.append(w)
    head = rng.standard_normal((dim, vocab)) / np.sqrt(dim)
    heads = {}
    if exit_heads:
        for k in range(1, depth + 1):
            heads[k] = np.asarray(head, dtype=np.float64)  # shared readout; can be overridden

    def embed(token_ids: np.ndarray) -> np.ndarray:
        return table[np.asarray(token_ids, dtype=np.int64)]

    def make_layer(idx: int) -> Callable[[np.ndarray], np.ndarray]:
        def layer(h: np.ndarray) -> np.ndarray:
            # Pre-norm residual block: h + tanh(h / ||h||) @ W
            norm = np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + 1e-6)
            return h + np.tanh(h / norm) @ mats[idx]
        return layer

    layers = [make_layer(i) for i in range(depth)]

    def lm_head(h: np.ndarray) -> np.ndarray:
        return h @ head

    def make_head(idx: int) -> Callable[[np.ndarray], np.ndarray]:
        return lm_head

    model = LayerSkipModel(embed, layers, lm_head,
                           exit_heads={k: make_head(k) for k in heads})
    return model


def main() -> int:
    """Run the ATLAS3-132-R2 suite and print the pass token only on success."""
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[3]
    suite = root / "tests" / "test_atlas3_132_early_exit_draft.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-1500:])
    if res.returncode != 0:
        print(res.stderr[-800:], file=sys.stderr)
        return 1
    print("ATLAS3_132_R2_EARLY_EXIT_DRAFT_OK: self-speculative early-exit draft generator verified")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
