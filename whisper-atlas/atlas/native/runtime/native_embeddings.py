"""Native hidden-state and embedding extractor for /v1/embeddings (ATLAS3-074-R2).

This module turns per-token hidden states into one embedding vector per input,
in the shape of the OpenAI /v1/embeddings response:

    {"object": "list", "data": [{"object": "embedding", "index": i, "embedding": [...]}],
     "model": ..., "usage": {"prompt_tokens": n, "total_tokens": n}}

Pooling modes:
- mean: average of the hidden states over the real (unpadded) tokens
- last: the hidden state of the final real token
- cls:  the hidden state of the first token

Optional L2 normalisation divides by the Euclidean norm, so cosine similarity
equals the dot product. The forward pass that produces hidden states is supplied
by the caller as `hidden_states_fn(token_ids) -> list[list[float]]` (one row per
token). That forward pass is not part of this module.
"""

from __future__ import annotations

import math
import sys
from typing import Callable, List, Sequence

POOL_MEAN = "mean"
POOL_LAST = "last"
POOL_CLS = "cls"
POOLS = (POOL_MEAN, POOL_LAST, POOL_CLS)

ERR_EMPTY_INPUT = "empty_input"
ERR_BAD_POOL = "bad_pooling"
ERR_BAD_HIDDEN = "bad_hidden_states"
ERR_TOO_MANY = "too_many_inputs"

MAX_INPUTS = 2048

HiddenFn = Callable[[Sequence[int]], List[List[float]]]


class EmbeddingError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def pool(hidden: List[List[float]], mode: str) -> List[float]:
    """Reduce [tokens][dim] hidden states to one vector."""
    if mode not in POOLS:
        raise EmbeddingError(ERR_BAD_POOL, f"pooling must be one of {POOLS}, got {mode!r}")
    if not hidden:
        raise EmbeddingError(ERR_BAD_HIDDEN, "no hidden states to pool")
    dim = len(hidden[0])
    if dim == 0 or any(len(row) != dim for row in hidden):
        raise EmbeddingError(ERR_BAD_HIDDEN, "hidden states must be a rectangular [tokens][dim] matrix")
    if mode == POOL_MEAN:
        n = len(hidden)
        return [sum(row[j] for row in hidden) / n for j in range(dim)]
    if mode == POOL_LAST:
        return list(hidden[-1])
    return list(hidden[0])


def l2_normalise(vec: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        raise EmbeddingError(ERR_BAD_HIDDEN, "cannot normalise a zero vector")
    return [v / norm for v in vec]


class EmbeddingExtractor:
    def __init__(self, hidden_states_fn: HiddenFn, model_name: str, dim: int):
        self._fn = hidden_states_fn
        self._model = model_name
        self._dim = dim

    def embed(self, token_batches: List[List[int]], pooling: str = POOL_MEAN,
              normalise: bool = True) -> dict:
        if not token_batches:
            raise EmbeddingError(ERR_EMPTY_INPUT, "no inputs")
        if len(token_batches) > MAX_INPUTS:
            raise EmbeddingError(ERR_TOO_MANY, f"{len(token_batches)} inputs is over {MAX_INPUTS}")
        if pooling not in POOLS:
            raise EmbeddingError(ERR_BAD_POOL, f"unknown pooling {pooling!r}")
        data = []
        total_tokens = 0
        for i, toks in enumerate(token_batches):
            if not toks:
                raise EmbeddingError(ERR_EMPTY_INPUT, f"input {i} has no tokens")
            hidden = self._fn(list(toks))
            if len(hidden) != len(toks):
                raise EmbeddingError(ERR_BAD_HIDDEN,
                                     f"got {len(hidden)} hidden rows for {len(toks)} tokens")
            vec = pool(hidden, pooling)
            if len(vec) != self._dim:
                raise EmbeddingError(ERR_BAD_HIDDEN, f"dim {len(vec)} != expected {self._dim}")
            if normalise:
                vec = l2_normalise(vec)
            data.append({"object": "embedding", "index": i, "embedding": vec})
            total_tokens += len(toks)
        return {
            "object": "list",
            "data": data,
            "model": self._model,
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens},
        }


def main() -> int:
    """Run the ATLAS3-074-R2 suite and print the pass token only after pytest succeeds."""
    import subprocess
    from pathlib import Path

    suite = Path(__file__).resolve().parents[3] / "tests" / "test_atlas3_074_embeddings.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-600:])
    if res.returncode != 0:
        print(res.stderr[-600:], file=sys.stderr)
        return 1
    print("ATLAS3-074-R2 PASS: native hidden-state and embedding extractor verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
