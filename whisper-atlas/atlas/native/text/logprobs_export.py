"""Export native logits as OpenAI chat token log-probability entries."""
from __future__ import annotations

import unittest
from typing import Protocol

import numpy as np


class TokenBytes(Protocol):
    def token_to_bytes(self, token_id: int) -> bytes: ...


def export_logprobs(
    logits: np.ndarray, sampled_id: int, tokenizer: TokenBytes, *, top_n: int = 0,
) -> dict:
    """Return one ``choices[].logprobs.content[]`` entry.

    Pass the logits defining the desired distribution, before or after sampling
    controls as appropriate. Negative infinity represents masked tokens.
    """
    scores = np.asarray(logits, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("logits must be a nonempty vocabulary vector")
    if type(top_n) is not int or not 0 <= top_n <= 20:
        raise ValueError("top_n must be an integer from 0 to 20")
    if type(sampled_id) is not int or not 0 <= sampled_id < scores.size:
        raise ValueError("sampled_id is outside the vocabulary")
    if np.isnan(scores).any() or np.isposinf(scores).any():
        raise ValueError("logits cannot include NaN or positive infinity")
    if not np.isfinite(scores[sampled_id]):
        raise ValueError("sampled token is masked")

    peak = np.max(scores)
    shifted = scores - peak
    normalizer = np.log(np.exp(shifted).sum())

    def entry(token_id: int) -> dict:
        raw = tokenizer.token_to_bytes(token_id)
        return {
            "token": raw.decode("utf-8", errors="replace"),
            "bytes": list(raw),
            "logprob": float(shifted[token_id] - normalizer),
        }

    result = entry(sampled_id)
    top_ids: list[int] = []
    if top_n:
        allowed = np.flatnonzero(np.isfinite(scores))
        count = min(top_n, allowed.size)
        ranked_scores = scores[allowed]
        boundary = np.partition(ranked_scores, ranked_scores.size - count)[-count]
        higher = allowed[ranked_scores > boundary].tolist()
        tied = allowed[ranked_scores == boundary][:count - len(higher)].tolist()
        top_ids = sorted(higher + tied, key=lambda token: (-scores[token], token))
    result["top_logprobs"] = [entry(token) for token in top_ids]
    return result


class LogprobsTests(unittest.TestCase):
    class Pieces:
        def token_to_bytes(self, token_id: int) -> bytes:
            return (b"a", b"\xc3", b"b", b"c", b"d")[token_id]

    def test_large_logits_match_normalized_reference(self):
        scores = np.array([10001, 10000, 9999, -np.inf])
        result = export_logprobs(scores, 1, self.Pieces(), top_n=5)
        expected = np.exp([1, 0, -1])
        expected /= expected.sum()
        self.assertAlmostEqual(result["logprob"], np.log(expected[1]))
        self.assertEqual(result["bytes"], [195])
        self.assertEqual(result["token"], "\ufffd")
        self.assertEqual([item["token"] for item in result["top_logprobs"]], ["a", "\ufffd", "b"])
        self.assertAlmostEqual(sum(np.exp(item["logprob"]) for item in result["top_logprobs"]), 1.0)

    def test_ties_at_cutoff_and_sample_outside_top_n(self):
        scores = np.array([2, 2, 4, 2, 1])
        result = export_logprobs(scores, 4, self.Pieces(), top_n=3)
        self.assertEqual(result["token"], "d")
        self.assertEqual([item["token"] for item in result["top_logprobs"]], ["b", "a", "\ufffd"])
        self.assertEqual(export_logprobs(scores, 0, self.Pieces())["top_logprobs"], [])

    def test_rejects_malformed_and_masked_inputs(self):
        for values, token, top in (
            ([], 0, 0), ([[1]], 0, 0), ([np.nan], 0, 0),
            ([np.inf], 0, 0), ([-np.inf, 0], 0, 0), ([0], -1, 0), ([0], 0, 21),
        ):
            with self.subTest(values=values, token=token, top=top), self.assertRaises(ValueError):
                export_logprobs(np.asarray(values), token, self.Pieces(), top_n=top)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(LogprobsTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("ATLAS3_099_R2_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
