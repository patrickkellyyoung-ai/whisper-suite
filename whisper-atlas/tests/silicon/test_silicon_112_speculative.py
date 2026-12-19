"""SILICON-112: Speculative Decoding exact-distribution & speedup test.

Proves the three claims that matter for the SILICON-098 engine:

1. **Exact distribution (analytic)** - for arbitrary target ``p`` and
   draft ``q``, the closed-form single-step output distribution of
   rejection sampling plus the residual correction equals ``p``
   token-for-token (Leviathan et al. identity), checked to 1e-12.
2. **Exact distribution (empirical)** - 20,000 single-token
   speculative samples match the target frequencies within 4-sigma
   sampling error, and the first-token distribution of multi-token
   rounds matches too.
3. **Speedup accounting** - with a perfect draft every round accepts
   all proposals plus the bonus token, so tokens are produced with
   fewer target *rounds* than target-only autoregression (measured
   in engine calls, the hardware-independent speedup metric).

Run: python tests/silicon/test_silicon_112_speculative.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.speculative import (  # noqa: E402
    SpeculativeEngine, residual_distribution,
)

P = [0.5, 0.3, 0.15, 0.05]
Q = [0.2, 0.4, 0.3, 0.1]


def const_model(probs):
    return lambda tokens: list(probs)


def analytic_single_step_p(p, q):
    """Closed-form P(output=x) for one speculative step."""
    accept_mass = sum(qi * min(1.0, pi / qi) if qi > 0 else 0.0
                      for pi, qi in zip(p, q))
    resid = residual_distribution(p, q)
    return [qi * (min(1.0, pi / qi) if qi > 0 else 0.0)
            + (1.0 - accept_mass) * ri
            for pi, qi, ri in zip(p, q, resid)]


def test_analytic_distribution_identity():
    cases = [
        (P, Q),
        ([0.25, 0.25, 0.25, 0.25], [0.97, 0.01, 0.01, 0.01]),
        ([0.9, 0.05, 0.03, 0.02], [0.05, 0.05, 0.05, 0.85]),
        ([1.0, 0.0, 0.0, 0.0], Q),
        ([0.5, 0.5, 0.0, 0.0], [0.0, 0.5, 0.5, 0.0]),
    ]
    for p, q in cases:
        got = analytic_single_step_p(p, q)
        for x in range(len(p)):
            assert abs(got[x] - p[x]) < 1e-12, (p, q, x, got[x], p[x])
        assert abs(sum(got) - 1.0) < 1e-12


def test_empirical_single_step_distribution():
    n = 20000
    counts = [0] * len(P)
    for seed in range(n):
        eng = SpeculativeEngine(const_model(Q), const_model(P),
                                speculation_len=1, seed=seed)
        out = eng.generate((0,), max_new_tokens=1)
        assert len(out.tokens) == 1
        counts[out.tokens[0]] += 1
    for x in range(len(P)):
        freq = counts[x] / n
        sigma = math.sqrt(P[x] * (1 - P[x]) / n)
        assert abs(freq - P[x]) <= 4 * sigma + 1e-9, (x, freq, P[x], sigma)
    print(f"  empirical: {counts} vs expected {[round(p * n) for p in P]}")


def test_empirical_first_token_of_multi_round():
    # Only the FIRST generated token is scored (its marginal must be p).
    n = 4000
    counts = [0] * len(P)
    target_calls = [0]

    def target(tokens):
        target_calls[0] += 1
        return list(P)

    for seed in range(n):
        eng = SpeculativeEngine(const_model(Q), target,
                                speculation_len=4, seed=10000 + seed)
        out = eng.generate((0,), max_new_tokens=5)
        counts[out.tokens[0]] += 1
    for x in range(len(P)):
        freq = counts[x] / n
        sigma = math.sqrt(P[x] * (1 - P[x]) / n)
        assert abs(freq - P[x]) <= 4 * sigma + 1e-9, (x, freq, P[x])


def test_perfect_draft_speedup_accounting():
    eng = SpeculativeEngine(const_model(P), const_model(P),
                            speculation_len=4, seed=1)
    result = eng.generate((0,), max_new_tokens=100)
    st = result.stats
    assert len(result.tokens) == 100
    assert st.acceptance_rate == 1.0 and st.rejected_rounds == 0
    # every round yields gamma+1 = 5 tokens for gamma+1 target positions
    # scored in ONE target pass; target-only decoding needs 100 passes.
    assert st.rounds == 20, st.rounds
    assert st.target_evals == 100            # positions scored
    assert st.target_evals // 5 == st.rounds  # grouped into 20 passes
    speedup = len(result.tokens) / st.rounds
    assert speedup == 5.0


def test_imperfect_draft_still_exact_and_terminates():
    eng = SpeculativeEngine(const_model(Q), const_model(P),
                            speculation_len=4, seed=42)
    result = eng.generate((0,), max_new_tokens=200)
    assert len(result.tokens) == 200
    assert result.finish_reason == "length"
    assert set(result.tokens) <= set(range(len(P)))
    assert 0.0 < result.stats.acceptance_rate < 1.0


def test_support_preservation_when_draft_zeroes_token():
    # draft never proposes token 3, but target puts mass there;
    # residual correction must still reach it after rejections.
    q_sparse = [0.5, 0.5, 0.0, 0.0]
    p_full = [0.4, 0.3, 0.2, 0.1]
    seen = set()
    for seed in range(3000):
        eng = SpeculativeEngine(const_model(q_sparse), const_model(p_full),
                                speculation_len=2, seed=seed)
        out = eng.generate((0,), max_new_tokens=3)
        seen.update(out.tokens)
    assert seen == {0, 1, 2, 3}, seen


def test_gpu_bridge_live():
    import torch
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available()
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    print(f"bridge: {drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s)")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-SILICON-112 PASS: speculative exact-distribution ({len(tests)} tests)")
    print("SILICON112_SPECULATIVE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
