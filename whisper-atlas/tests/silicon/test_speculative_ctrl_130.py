"""ATLAS3-130 acceptance: speculative decoding controller (adaptive K 4..8).

Run: python tests/silicon/test_speculative_ctrl_130.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.native.perf.speculative_ctrl import (  # noqa: E402
    SpecControlError, SpeculativeController, estimate_speedup,
)

VOCAB = 8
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


def markov(table):
    return lambda tokens: list(table[(tokens[-1] % len(table)) if tokens else 0])


def shifted(table, shift=0.13):
    def sh(row):
        return [max(0.001, p + (shift if i == 0 else -shift / 7)) for i, p in enumerate(row)]
    return markov([sh(r) for r in table])


TARGET = markov(TARGET_TABLE)
DRAFT = shifted(TARGET_TABLE)


def test_perfect_draft_greedy_exact_and_k_grows():
    ctl = SpeculativeController(TARGET, TARGET, k_min=4, k_max=8, greedy=True)
    result = ctl.generate((0,), max_new_tokens=40)
    toks, seq = [0], []
    for _ in range(40):
        nxt = max(range(VOCAB), key=lambda i: TARGET(tuple(toks))[i])
        seq.append(nxt); toks.append(nxt)
    assert result.tokens == seq
    assert ctl.stats.acceptance_rate == 1.0
    assert ctl.current_k() == 5  # grew once after a perfect generation
    assert ctl.stats_dict()["rounds"] > 0


def test_k_bounds_enforced():
    ctl = SpeculativeController(DRAFT, TARGET, k_min=4, k_max=5, seed=3)
    for _ in range(6):
        ctl.generate((1,), max_new_tokens=30)
    assert 4 <= ctl.current_k() <= 5
    assert all(4 <= k <= 5 for k in ctl.stats.k_history)
    for bad in ((0, 8), (9, 4), (4, 99)):
        try:
            SpeculativeController(DRAFT, TARGET, k_min=bad[0], k_max=bad[1])
        except SpecControlError:
            pass
        else:
            raise AssertionError(f"expected SpecControlError for k={bad}")


def test_k_shrinks_on_rejection_heavy_draft():
    def bad_draft(tokens):
        return [0.0, 0.0, 1.0] + [0.0] * 5
    ctl = SpeculativeController(bad_draft, TARGET, k_min=4, k_max=8, seed=5)
    ctl.k = 8
    ctl.generate((0,), max_new_tokens=60)
    assert ctl.current_k() < 8
    assert ctl.stats.acceptance_rate < 0.9


def test_sampling_correct_length_and_speedup_estimate():
    ctl = SpeculativeController(DRAFT, TARGET, k_min=4, k_max=8, seed=11)
    result = ctl.generate((2,), max_new_tokens=120)
    assert len(result.tokens) == 120
    assert set(result.tokens) <= {0, 1, 2}
    speedup = ctl.speedup_estimate()
    assert speedup >= 1.0, speedup
    print(f"  speedup estimate: {speedup}x stats={ctl.stats_dict()}")


def test_fallback_on_broken_draft():
    def exploding_draft(tokens):
        raise RuntimeError("draft exploded")
    ctl = SpeculativeController(exploding_draft, TARGET, k_min=4, k_max=8, seed=2)
    result = ctl.generate((0,), max_new_tokens=15)
    assert len(result.tokens) == 15
    assert ctl.stats.fallbacks == 1
    assert ctl.speculation_enabled is False
    assert ctl.current_k() == 4  # reset to floor


def test_vocab_mismatch_rejected():
    def wide_draft(tokens):
        return [0.1] * 16
    ctl = SpeculativeController(wide_draft, TARGET, k_min=4, k_max=8, seed=1)
    try:
        ctl.generate((0,), max_new_tokens=5)
    except SpecControlError as e:
        assert "vocab" in str(e)
    else:
        raise AssertionError("expected vocab SpecControlError")


def test_eos_and_zero_length():
    ctl = SpeculativeController(TARGET, TARGET, greedy=True, seed=0)
    r = ctl.generate((2,), max_new_tokens=50, eos_token_id=2)
    assert r.finish_reason == "stop" and r.tokens == [2]
    r0 = ctl.generate((1,), max_new_tokens=0)
    assert r0.tokens == [] and r0.finish_reason == "length"


def test_determinism_same_seed_path():
    a = SpeculativeController(DRAFT, TARGET, k_min=4, k_max=8, seed=21)
    b = SpeculativeController(DRAFT, TARGET, k_min=4, k_max=8, seed=21)
    ra = a.generate((3,), max_new_tokens=40)
    rb = b.generate((3,), max_new_tokens=40)
    # different per-generation seeds are same-seed+gen count, so sequences match
    assert ra.tokens == rb.tokens


def test_gpu_bridge_live():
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
    print(f"ATLAS3-130 PASS: speculative controller ({len(tests)} tests)")
    print("ATLAS3_130_SPECULATIVE_CTRL_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
