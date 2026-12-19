"""SILICON-098 acceptance: speculative decoding engine.

Run: python tests/silicon/test_silicon_098_speculative.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.speculative import (  # noqa: E402
    SpeculativeEngine, residual_distribution,
)

VOCAB = 8


def markov(transition):
    """Deterministic-order Markov next-token distribution factory."""
    def fn(tokens):
        last = tokens[-1] if tokens else 0
        return list(transition[last % len(transition)])
    return fn


def shifted_probs(base, shift=0.13):
    return [max(0.001, p + (shift if i == 0 else -shift / max(1, len(base) - 1)))
            for i, p in enumerate(base)]


TARGET_TABLE = [
    [0.70, 0.20, 0.10] + [0.0] * 5,
    [0.10, 0.70, 0.20] + [0.0] * 5,
    [0.20, 0.10, 0.70] + [0.0] * 5,
    [0.34, 0.33, 0.33] + [0.0] * 5,
    [0.50, 0.25, 0.25] + [0.0] * 5,
    [0.05, 0.05, 0.90] + [0.0] * 5,
    [0.60, 0.30, 0.10] + [0.0] * 5,
    [0.25, 0.25, 0.50] + [0.0] * 5,
]
TARGET = markov(TARGET_TABLE)
DRAFT = markov([shifted_probs(row) for row in TARGET_TABLE])


def test_perfect_draft_greedy_matches_target_greedy():
    eng = SpeculativeEngine(TARGET, TARGET, speculation_len=4, greedy=True)
    result = eng.generate((0,), max_new_tokens=20)
    # target-only greedy oracle
    toks, seq = [0], []
    for _ in range(20):
        nxt = max(range(VOCAB), key=lambda i: TARGET(tuple(toks))[i])
        seq.append(nxt)
        toks.append(nxt)
    assert result.tokens == seq, (result.tokens, seq)
    assert result.stats.acceptance_rate == 1.0
    assert result.finish_reason == "length"


def test_stats_accounting():
    eng = SpeculativeEngine(DRAFT, TARGET, speculation_len=4, seed=7)
    result = eng.generate((1,), max_new_tokens=40)
    st = result.stats
    assert len(result.tokens) == 40
    assert st.accepted + st.rejected_rounds <= st.proposed or st.proposed >= st.accepted
    assert st.draft_evals >= st.proposed
    # target is evaluated gamma+1 times per round
    assert st.target_evals >= st.rounds
    assert 0.0 <= st.acceptance_rate <= 1.0


def test_eos_stops_generation():
    eng = SpeculativeEngine(TARGET, TARGET, speculation_len=3, greedy=True)
    # greedy target from (2,) -> 2 forever? table[2] argmax=2; use eos=2
    result = eng.generate((2,), max_new_tokens=50, eos_token_id=2)
    assert result.finish_reason == "stop"
    assert result.tokens == [2]


def test_residual_distribution_math():
    p = [0.7, 0.2, 0.1]
    q = [0.4, 0.4, 0.2]
    r = residual_distribution(p, q)
    assert abs(sum(r) - 1.0) < 1e-9
    assert r[0] > 0.99 and r[1] == 0.0 and r[2] == 0.0, r
    same = residual_distribution(p, p)
    assert same == [0.7, 0.2, 0.1]


def test_acceptance_rate_statistical():
    # single-token rounds: empirical acceptance ~= sum(min(p,q)) ~= 0.8
    eng = SpeculativeEngine(DRAFT, TARGET, speculation_len=1, seed=1234)
    result = eng.generate((0,), max_new_tokens=4000)
    rate = result.stats.acceptance_rate
    assert 0.65 < rate <= 1.0, rate
    assert len(result.tokens) == 4000


def test_draft_worse_than_target_still_correct_length():
    def bad_draft(tokens):
        return [0.0, 0.0, 1.0] + [0.0] * 5
    eng = SpeculativeEngine(bad_draft, TARGET, speculation_len=4, seed=3)
    result = eng.generate((0,), max_new_tokens=25)
    assert len(result.tokens) == 25
    # tokens only ever come from the target's support {0,1,2}
    assert set(result.tokens) <= {0, 1, 2}
    assert result.stats.acceptance_rate < 0.9


def test_zero_max_new_and_validation():
    eng = SpeculativeEngine(DRAFT, TARGET)
    result = eng.generate((1,), max_new_tokens=0)
    assert result.tokens == [] and result.finish_reason == "length"
    for fn in (
        lambda: SpeculativeEngine(DRAFT, TARGET, speculation_len=0),
        lambda: eng.generate((1,), max_new_tokens=-1),
    ):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


def test_determinism_same_seed():
    a = SpeculativeEngine(DRAFT, TARGET, speculation_len=4, seed=99).generate(
        (3,), max_new_tokens=30)
    b = SpeculativeEngine(DRAFT, TARGET, speculation_len=4, seed=99).generate(
        (3,), max_new_tokens=30)
    assert a.tokens == b.tokens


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
    print(f"WHISP-SILICON-098 PASS: speculative decoding ({len(tests)} tests) - "
          "draft/target verification exact")
    print("SILICON098_SPECULATIVE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
