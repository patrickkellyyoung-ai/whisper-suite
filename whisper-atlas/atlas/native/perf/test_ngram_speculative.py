"""Tests for n-gram / prompt-lookup speculative decoding (ATLAS3-133-R2)."""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import ngram_speculative as ns  # noqa: E402


# ---- helpers -----------------------------------------------------------------

def table_target(table, vocab=None):
    """Deterministic next-token table target: logits one-hot on table[last]."""
    vocab = vocab or (max(table) + 1 if table else 1)
    table = list(table)

    def target(seq):
        rows = np.full((len(seq), vocab), -1e9, dtype=np.float64)
        for t, tok in enumerate(seq):
            rows[t, table[int(tok) % len(table)]] = 0.0
        return rows

    return target


def cyclic_target(n=6, vocab=8):
    return table_target([(i + 1) % n for i in range(n)], vocab=vocab)


# ---- drafter: prompt lookup ------------------------------------------------

def test_draft_finds_previous_occurrence_continuation():
    d = ns.PromptLookupDrafter(max_ngram=3, min_ngram=1, max_draft=8)
    d.add_tokens([10, 20, 30, 40, 50, 60, 10, 20, 30])
    # Suffix (10,20,30) occurred at pos 0 with continuation 40,50,60.
    assert d.draft(k=2) == [40, 50]
    assert d.draft(k=8) == [40, 50, 60, 10, 20, 30]


def test_draft_prefers_most_recent_occurrence():
    d = ns.PromptLookupDrafter(max_ngram=3, min_ngram=1, max_draft=4)
    d.add_tokens([1, 2, 9, 1, 2, 7, 1, 2])
    # Suffix bigram (1,2) occurs at 0 and 3; most recent usable is 3 -> 7.
    assert d.draft(k=1) == [7]


def test_draft_falls_back_to_shorter_ngram():
    d = ns.PromptLookupDrafter(max_ngram=3, min_ngram=2, max_draft=4)
    # Suffix trigram (9,5,6) unseen earlier; bigram (5,6) at pos 0 -> 7.
    d.add_tokens([5, 6, 7, 9, 5, 6])
    assert d.draft(k=1) == [7]
    assert d.draft(k=4) == [7, 9, 5, 6]


def test_draft_returns_empty_when_no_match():
    d = ns.PromptLookupDrafter(max_ngram=3, min_ngram=2, max_draft=4)
    d.add_tokens([1, 2, 3, 4, 5])
    assert d.draft(k=4) == []


def test_draft_empty_for_k_zero_and_empty_sequence():
    d = ns.PromptLookupDrafter()
    assert d.draft(k=0) == []
    d.add_tokens([1, 2, 1, 2])
    assert d.draft(k=0) == []


def test_draft_supports_repeated_unigram_and_string_tokens():
    d = ns.PromptLookupDrafter(max_ngram=2, min_ngram=1, max_draft=3)
    d.add_tokens([1, 1, 1, 1, 1])
    assert d.draft(k=2) == [1]
    ds = ns.PromptLookupDrafter(max_ngram=2, min_ngram=1, max_draft=3)
    ds.add_tokens(["a", "b", "c", "a", "b"])
    assert ds.draft(k=1) == ["c"]
    assert ds.draft(k=3) == ["c", "a", "b"]


def test_draft_never_exceeds_k():
    tokens = list(range(20))
    d = ns.PromptLookupDrafter(max_ngram=3, min_ngram=1, max_draft=10)
    d.add_tokens(tokens + tokens[:5])
    out = d.draft(k=3)
    assert len(out) <= 3
    assert out == tokens[5:8]


def test_occurrences_reports_all_start_positions():
    d = ns.PromptLookupDrafter(max_ngram=3, min_ngram=1)
    d.add_tokens([1, 2, 1, 2, 1, 2])
    assert d.occurrences([1, 2]) == [0, 2, 4]
    assert d.occurrences([1, 3]) == []
    assert d.occurrences([1, 2, 1, 2]) == []


def test_incremental_index_matches_stateless_draft():
    rng = np.random.default_rng(7)
    tokens = [int(x) for x in rng.integers(0, 4, size=60)]
    d = ns.PromptLookupDrafter(max_ngram=4, min_ngram=1, max_draft=6)
    pos = 0
    for step in (1, 3, 2, 10, 5, 39):
        chunk = tokens[pos:pos + step]
        d.add_tokens(chunk)
        pos += len(chunk)
        assert d.draft(k=5) == ns.prompt_lookup_draft(tokens[:pos], k=5,
                                                      max_ngram=4, min_ngram=1)


def test_invalid_drafter_config_and_k_rejected():
    with pytest.raises(ns.NgramSpecError):
        ns.PromptLookupDrafter(max_ngram=0)
    with pytest.raises(ns.NgramSpecError):
        ns.PromptLookupDrafter(min_ngram=4, max_ngram=3)
    with pytest.raises(ns.NgramSpecError):
        ns.PromptLookupDrafter(max_draft=-1)
    with pytest.raises(ns.NgramSpecError):
        ns.PromptLookupDrafter(max_ngram=True)
    d = ns.PromptLookupDrafter()
    d.add_tokens([1, 2])
    with pytest.raises(ns.NgramSpecError):
        d.draft(k=-2)


# ---- verification ------------------------------------------------------------

def one_hot_rows(tokens, vocab=10):
    rows = np.full((len(tokens), vocab), -1e9)
    for i, t in enumerate(tokens):
        rows[i, t] = 0.0
    return rows


def test_verify_greedy_accepts_all_and_returns_bonus():
    # context_len=2, draft=[5,6]; rows predict draft then bonus 7.
    rows = one_hot_rows([0, 5, 6, 7])
    assert ns.verify_greedy(rows, [5, 6], context_len=2) == (2, 7)


def test_verify_greedy_stops_at_first_mismatch():
    rows = one_hot_rows([0, 5, 9, 7])   # draft[1]=6 expected, target says 9
    assert ns.verify_greedy(rows, [5, 6], context_len=2) == (1, 9)
    rows2 = one_hot_rows([0, 4, 6, 7])  # mismatch immediately
    assert ns.verify_greedy(rows2, [5, 6], context_len=2) == (0, 4)


def test_verify_greedy_rejects_bad_shapes():
    rows = one_hot_rows([0, 5])
    with pytest.raises(ns.NgramSpecError):
        ns.verify_greedy(rows, [5], context_len=0)
    with pytest.raises(ns.NgramSpecError):
        ns.verify_greedy(rows, [5, 6, 7], context_len=1)
    with pytest.raises(ns.NgramSpecError):
        ns.verify_greedy(np.zeros(3), [5], context_len=1)


# ---- generation --------------------------------------------------------------

def test_greedy_baseline_follows_table_and_respects_budget():
    target = cyclic_target()
    assert ns.generate_greedy(target, [4], max_new_tokens=5) == [5, 0, 1, 2, 3]
    assert ns.generate_greedy(target, [4], max_new_tokens=0) == []
    assert len(ns.generate_greedy(target, [4], max_new_tokens=20)) == 20


def test_speculative_matches_greedy_on_simple_prompt():
    target = cyclic_target()
    prompt = [0, 1, 2]
    base = ns.generate_greedy(target, prompt, max_new_tokens=15)
    res = ns.speculative_decode(target, prompt, max_new_tokens=15)
    assert res.tokens == base
    assert res.stats["target_calls"] <= 15
    assert res.stats["rounds"] == res.stats["target_calls"]


def test_prompt_lookup_speeds_up_repetitive_prompt_with_identical_output():
    target = cyclic_target(n=6, vocab=8)
    # Prompt contains the pattern 1,2,3,4,5,1,2,3 so drafts of [4,5,1,...] hit.
    prompt = [1, 2, 3, 4, 5, 1, 2, 3]
    out = ns.speculative_decode(target, prompt, max_new_tokens=24, k=6)
    base = ns.generate_greedy(target, prompt, max_new_tokens=24)
    assert out.tokens == base
    st = out.stats
    assert st["drafted"] > 0
    assert st["accepted"] > 0
    assert 0.0 < st["acceptance_rate"] <= 1.0
    assert st["target_calls"] < 24
    assert st["speedup_vs_naive"] > 1.0
    assert st["bonus_tokens"] >= 1
    assert st["acceptance_rate"] > 0.8
    # Prompt contains a 5->1 jump the target replaces with 5->0, so at most a
    # couple of drafts are corrected; the token stream still matches greedy.


def test_first_mismatch_bonus_token_is_kept():
    # Target always predicts 0 regardless of context; draft from prompt can
    # propose 1s, which must be rejected and replaced by the target's 0.
    table = [0, 0, 0]
    target = table_target(table, vocab=3)
    prompt = [1, 1, 1, 1]
    base = ns.generate_greedy(target, prompt, max_new_tokens=6)
    assert base == [0, 0, 0, 0, 0, 0]
    res = ns.speculative_decode(target, prompt, max_new_tokens=6, k=4)
    assert res.tokens == base
    assert res.stats["rejected_rounds"] >= 1
    assert res.stats["accepted"] < res.stats["drafted"]


def test_eos_stops_both_decoders_at_same_token():
    # Cycle 0->1->2->3->0; end at first 3.
    target = table_target([1, 2, 3, 0], vocab=4)
    prompt = [0]
    base = ns.generate_greedy(target, prompt, max_new_tokens=20, eos_id=3)
    res = ns.speculative_decode(target, prompt, max_new_tokens=20, eos_id=3)
    assert res.tokens == base
    assert res.tokens[-1] == 3
    assert 3 not in res.tokens[:-1]


def test_budget_smaller_than_draft_is_respected():
    target = cyclic_target()
    prompt = [1, 2, 3, 4, 1, 2]
    base = ns.generate_greedy(target, prompt, max_new_tokens=2)
    res = ns.speculative_decode(target, prompt, max_new_tokens=2, k=8)
    assert res.tokens == base
    assert len(res.tokens) == 2


def test_zero_budget_returns_empty_stats():
    res = ns.speculative_decode(cyclic_target(), [0, 1], max_new_tokens=0)
    assert res.tokens == []
    assert res.stats["rounds"] == 0
    assert res.stats["target_calls"] == 0
    assert res.stats["speedup_vs_naive"] == 0.0


def test_empty_prompt_and_bad_budget_rejected():
    with pytest.raises(ns.NgramSpecError):
        ns.speculative_decode(cyclic_target(), [], max_new_tokens=4)
    with pytest.raises(ns.NgramSpecError):
        ns.speculative_decode(cyclic_target(), [0], max_new_tokens=-1)
    with pytest.raises(ns.NgramSpecError):
        ns.generate_greedy(cyclic_target(), [], max_new_tokens=4)


def test_drafter_tracks_generated_tokens():
    target = cyclic_target()
    drafter = ns.PromptLookupDrafter(max_ngram=3, min_ngram=1, max_draft=4)
    prompt = [0, 1, 2]
    res = ns.speculative_decode(target, prompt, max_new_tokens=10, drafter=drafter)
    assert drafter.tokens == prompt + res.tokens


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_differential_against_greedy_random_tables(seed):
    rng = np.random.default_rng(seed)
    vocab = 6
    table = [int(x) for x in rng.integers(0, vocab, size=vocab)]
    target = table_target(table, vocab=vocab)
    prompt = [int(x) for x in rng.integers(0, vocab, size=int(rng.integers(1, 12)))]
    n_new = 40
    base = ns.generate_greedy(target, prompt, max_new_tokens=n_new)
    res = ns.speculative_decode(target, prompt, max_new_tokens=n_new, k=5)
    assert res.tokens == base
    st = res.stats
    assert st["rounds"] == st["target_calls"]
    assert st["accepted"] <= st["drafted"]
    assert st["target_calls"] <= n_new
    assert st["naive_target_calls"] == len(res.tokens)
    # Speedup identity holds whenever at least one call was made.
    if st["target_calls"]:
        assert st["speedup_vs_naive"] == round(
            st["naive_target_calls"] / st["target_calls"], 4)


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3_133_OK")
    raise SystemExit(code)
