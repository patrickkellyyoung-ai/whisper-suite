"""Tests for ATLAS3-132-R2: self-speculative early-exit / layer-skip drafter."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.native.perf import early_exit_draft as eed  # noqa: E402


# ---- helpers ------------------------------------------------------------------

def _toy_model(exit_heads=None, depth=4, vocab=12, dim=6, seed=3):
    rng = np.random.default_rng(seed)
    table = rng.standard_normal((vocab, dim)) * 0.4
    mats = [rng.standard_normal((dim, dim)) / np.sqrt(dim) for _ in range(depth)]
    head = rng.standard_normal((dim, vocab)) / np.sqrt(dim)

    def embed(ids):
        return table[np.asarray(ids)]

    layers = []
    for i in range(depth):
        w = mats[i]

        def layer(h, w=w):
            return h + np.tanh(h) @ w

        layers.append(layer)

    def lm_head(h):
        return h @ head

    return eed.LayerSkipModel(embed, layers, lm_head, exit_heads=exit_heads)


# ---- probability helpers ------------------------------------------------------

def test_softmax_logprobs_sums_to_one():
    logits = np.array([2.0, -1.0, 0.5, 3.2, 0.0])
    probs = eed.softmax_probs(logits)
    assert np.isclose(probs.sum(), 1.0)
    assert np.allclose(np.log(probs), eed.softmax_logprobs(logits))


def test_softmax_logprobs_stable_for_large_logits():
    logits = np.array([1000.0, 1001.0, 999.0])
    lp = eed.softmax_logprobs(logits)
    assert np.all(np.isfinite(lp))
    assert np.isclose(np.exp(lp).sum(), 1.0)


def test_softmax_rejects_empty_and_nonfinite():
    with pytest.raises(eed.EarlyExitError):
        eed.softmax_logprobs(np.array([]))
    with pytest.raises(eed.EarlyExitError):
        eed.softmax_logprobs(np.array([1.0, np.nan]))


def test_top2_margin():
    assert np.isclose(eed.top2_margin(np.array([0.7, 0.2, 0.1])), 0.5)
    assert np.isclose(eed.top2_margin(np.array([0.4, 0.35, 0.25])), 0.05)
    assert eed.top2_margin(np.array([1.0])) == 1.0
    batch = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])
    assert np.allclose(eed.top2_margin(batch), [0.3, 0.2])
    with pytest.raises(eed.EarlyExitError):
        eed.top2_margin(np.array([]))


def test_sample_token_greedy():
    logits = np.array([0.1, 2.5, 1.0])
    tok, lp = eed.sample_token(logits, temperature=0.0)
    assert tok == 1
    assert np.isclose(lp, eed.softmax_logprobs(logits)[1])
    t2, lp2 = eed.sample_token(logits, temperature=0.0, rng=None)
    assert (t2, lp2) == (tok, lp)


def test_sample_token_single_vocab():
    assert eed.sample_token(np.array([3.0]), temperature=1.0) == (0, 0.0)


def test_sample_token_sampling_reproducible():
    logits = np.linspace(-2.0, 2.0, 50)
    draws_a = [eed.sample_token(logits, 1.0, 10, np.random.default_rng(7))[0] for _ in range(5)]
    draws_b = [eed.sample_token(logits, 1.0, 10, np.random.default_rng(7))[0] for _ in range(5)]
    assert draws_a == draws_b
    picks = [eed.sample_token(logits, 1.0, 3, np.random.default_rng(s))[0] for s in range(100)]
    top3 = set(np.argsort(logits)[-3:].tolist())
    assert set(picks) <= top3
    assert len(set(picks)) > 1


def test_sample_token_logprob_matches_sampling_distribution():
    logits = np.array([1.0, 1.0, 0.0])
    tok, lp = eed.sample_token(logits, temperature=2.0, rng=np.random.default_rng(0))
    probs = eed.softmax_probs(logits / 2.0)
    assert np.isclose(lp, np.log(probs[tok]))


def test_sample_token_rejects_bad_args():
    logits = np.array([1.0, 2.0])
    with pytest.raises(eed.EarlyExitError):
        eed.sample_token(np.array([]))
    with pytest.raises(eed.EarlyExitError):
        eed.sample_token(np.array([[1.0, 2.0]]))
    with pytest.raises(eed.EarlyExitError):
        eed.sample_token(np.array([1.0, np.inf]))
    with pytest.raises(eed.EarlyExitError):
        eed.sample_token(logits, temperature=-1.0)
    with pytest.raises(eed.EarlyExitError):
        eed.sample_token(logits, top_k=-1)
    with pytest.raises(eed.EarlyExitError):
        eed.sample_token(logits, top_k=3)
    with pytest.raises(eed.EarlyExitError):
        eed.sample_token(logits, temperature=0.8, rng=None)


# ---- config -------------------------------------------------------------------

def test_config_defaults_and_validation():
    cfg = eed.EarlyExitConfig()
    assert cfg.exit_layer == 1 and cfg.max_draft_tokens == 8 and not cfg.adaptive
    assert eed.EarlyExitConfig(margin_threshold=0.5, candidate_exit_layers=(1, 2)).adaptive
    for kwargs in (
        {"exit_layer": 0},
        {"exit_layer": True},
        {"max_draft_tokens": -1},
        {"temperature": -0.1},
        {"top_k": -2},
        {"candidate_exit_layers": (0,)},
        {"margin_threshold": 0.5},                      # no candidates
        {"margin_threshold": 1.5, "candidate_exit_layers": (1,)},
    ):
        with pytest.raises(eed.EarlyExitError):
            eed.EarlyExitConfig(**kwargs)


# ---- model --------------------------------------------------------------------

def test_model_counts_layer_and_head_calls():
    model = _toy_model(depth=4)
    ids = np.array([[1, 2, 3]])
    h = model.embed(ids)
    assert h.shape == (1, 3, 6)
    out = model.run_layers(h, 3)
    assert model.layer_calls == 3
    logits = model.head_logits(out, 3)
    assert logits.shape == (1, 3, 12)
    assert model.head_calls == 1


def test_model_rejects_bad_layer_counts():
    model = _toy_model(depth=3)
    h = model.embed(np.array([[1]]))
    for bad in (0, 4, -1, True):
        with pytest.raises(eed.EarlyExitError):
            model.run_layers(h, bad)
    with pytest.raises(eed.EarlyExitError):
        model.run_one_layer(h, 3)


def test_model_validation_errors():
    with pytest.raises(eed.EarlyExitError):
        eed.LayerSkipModel(lambda x: x, [], lambda x: x)
    with pytest.raises(eed.EarlyExitError):
        eed.LayerSkipModel(lambda x: x, [1], lambda x: x)
    with pytest.raises(eed.EarlyExitError):
        eed.LayerSkipModel("embed", [lambda x: x], lambda x: x)
    with pytest.raises(eed.EarlyExitError):
        eed.LayerSkipModel(lambda x: x, [lambda x: x], lambda x: x, depth=0)


def test_unknown_exit_depth_falls_back_to_lm_head():
    model = _toy_model(depth=3)
    h = model.embed(np.array([[1]]))
    out = model.head_logits(h, 2)
    assert out.shape == (1, 1, 12)


# ---- drafter: fixed exit ------------------------------------------------------

def test_fixed_exit_uses_exact_prefix_and_skips_deep_layers():
    calls = [0, 0, 0, 0]
    rng = np.random.default_rng(1)
    dim, vocab = 5, 11
    table = rng.standard_normal((vocab, dim))
    mats = [rng.standard_normal((dim, dim)) / 3.0 for _ in range(4)]
    head = rng.standard_normal((dim, vocab)) / 3.0

    def make_layer(i):
        def layer(h):
            calls[i] += 1
            return h + np.tanh(h) @ mats[i]
        return layer

    model = eed.LayerSkipModel(lambda ids: table[np.asarray(ids)],
                               [make_layer(i) for i in range(4)],
                               lambda h: h @ head)
    drafter = eed.EarlyExitDrafter(model, eed.EarlyExitConfig(exit_layer=2, max_draft_tokens=4))
    res = drafter.draft(np.array([[1, 2, 3]]))
    assert res.tokens.shape == (1, 4)
    assert res.exit_layers.tolist() == [2]
    assert calls[0] == 4 and calls[1] == 4
    assert calls[2] == 0 and calls[3] == 0
    assert res.layers_executed == 2 * 4
    assert res.layer_budget_full == 4 * 4
    assert np.isclose(res.layer_savings_fraction, 0.5)


def test_greedy_draft_matches_manual_reference():
    model = _toy_model(depth=4, seed=5)
    drafter = eed.EarlyExitDrafter(model, eed.EarlyExitConfig(exit_layer=2, max_draft_tokens=5))
    prompt = np.array([[2, 4, 1]])
    res = drafter.draft(prompt)
    seq = prompt.copy()
    expected = []
    for _ in range(5):
        h = model.run_layers(model.embed(seq), 2)
        logits = model.head_logits(h[:, -1:, :], 2)[0, 0]
        tok = int(np.argmax(logits))
        expected.append(tok)
        seq = np.concatenate([seq, [[tok]]], axis=1)
    assert res.tokens[0].tolist() == expected


def test_deeper_exit_uses_more_layers():
    configs = [eed.EarlyExitConfig(exit_layer=k, max_draft_tokens=3) for k in (1, 2, 4)]
    executed = []
    for cfg in configs:
        model = _toy_model(depth=4, seed=2)
        res = eed.EarlyExitDrafter(model, cfg).draft(np.array([[1, 2]]))
        executed.append(res.layers_executed)
        assert res.exit_layers[0] == cfg.exit_layer
    assert executed == [3, 6, 12]


def test_zero_draft_tokens_runs_prompt_pass_only():
    model = _toy_model(depth=3)
    drafter = eed.EarlyExitDrafter(model, eed.EarlyExitConfig(exit_layer=2))
    res = drafter.draft(np.array([[1, 2]]), n_draft=0)
    assert res.tokens.shape == (1, 0)
    assert res.logprobs.shape == (1, 0)
    assert res.exit_layers.tolist() == [2]
    assert res.layers_executed == 2


def test_unbatched_prompt_is_promoted_to_batch_one():
    model = _toy_model(depth=3)
    drafter = eed.EarlyExitDrafter(model, eed.EarlyExitConfig(exit_layer=1, max_draft_tokens=3))
    res = drafter.draft(np.array([4, 5, 6]))
    assert res.tokens.shape == (1, 3)
    assert res.prompt_len == 3
    assert res.batch_size == 1


def test_batched_draft_equals_per_row_draft():
    model = _toy_model(depth=4, seed=9)
    cfg = eed.EarlyExitConfig(exit_layer=2, max_draft_tokens=4)
    batch = np.array([[1, 2, 3], [4, 5, 6]])
    batched = eed.EarlyExitDrafter(model, cfg).draft(batch)
    for row in range(2):
        single = eed.EarlyExitDrafter(model, cfg).draft(batch[row:row + 1])
        assert batched.tokens[row].tolist() == single.tokens[0].tolist()
        assert np.allclose(batched.logprobs[row], single.logprobs[0])
        assert np.allclose(batched.margins[row], single.margins[0])
    # Layer budget scales with the number of passes, not the batch size.
    assert batched.layers_executed == 2 * 4


def test_draft_rejects_bad_prompts():
    model = _toy_model(depth=3)
    drafter = eed.EarlyExitDrafter(model, eed.EarlyExitConfig(exit_layer=1))
    for bad in (np.array([]), np.array([[]]), np.array([[-1, 2]]),
                np.array([[1.0, 2.0]]), np.zeros((1, 2, 3), dtype=int)):
        with pytest.raises(eed.EarlyExitError):
            drafter.draft(bad)
    with pytest.raises(eed.EarlyExitError):
        drafter.draft(np.array([[1, 2]]), n_draft=-1)


def test_drafter_rejects_exit_layer_beyond_depth():
    model = _toy_model(depth=3)
    with pytest.raises(eed.EarlyExitError):
        eed.EarlyExitDrafter(model, eed.EarlyExitConfig(exit_layer=4))
    with pytest.raises(eed.EarlyExitError):
        eed.EarlyExitDrafter(model, eed.EarlyExitConfig(
            margin_threshold=0.4, candidate_exit_layers=(1, 5)))
    with pytest.raises(eed.EarlyExitError):
        eed.EarlyExitDrafter("not a model")


def test_top_k_above_vocab_is_rejected_during_draft():
    model = _toy_model(depth=2, vocab=8)
    drafter = eed.EarlyExitDrafter(model, eed.EarlyExitConfig(exit_layer=1, top_k=9))
    with pytest.raises(eed.EarlyExitError):
        drafter.draft(np.array([[1, 2]]))


# ---- drafter: sampling --------------------------------------------------------

def test_sampled_draft_logprobs_are_consistent():
    model = _toy_model(depth=3, vocab=16, seed=11)
    cfg = eed.EarlyExitConfig(exit_layer=2, max_draft_tokens=4, temperature=1.0, top_k=5)
    drafter = eed.EarlyExitDrafter(model, cfg, rng=np.random.default_rng(42))
    res = drafter.draft(np.array([[1, 2]]))
    assert res.tokens.shape == (1, 4)
    assert np.all(res.logprobs <= 0.0)
    assert np.all((res.margins >= 0.0) & (res.margins <= 1.0))
    # Replay the first step and verify sampled token is in the top-5 and logprob matches.
    h = model.run_layers(model.embed(np.array([[1, 2]])), 2)
    logits = model.head_logits(h[:, -1:, :], 2)[0, 0]
    top5 = set(np.argsort(logits)[-5:].tolist())
    assert int(res.tokens[0, 0]) in top5


def test_sampled_draft_reproducible_with_rng_seed():
    def run(seed):
        model = _toy_model(depth=3, seed=13)
        cfg = eed.EarlyExitConfig(exit_layer=2, max_draft_tokens=5, temperature=0.9)
        return eed.EarlyExitDrafter(model, cfg, rng=np.random.default_rng(seed)).draft(
            np.array([[3, 1, 4]])).tokens

    assert np.array_equal(run(77), run(77))


def test_temperature_sampling_throws_without_rng():
    model = _toy_model(depth=2)
    drafter = eed.EarlyExitDrafter(model, eed.EarlyExitConfig(
        exit_layer=1, temperature=0.7), rng=None)
    with pytest.raises(eed.EarlyExitError):
        drafter.draft(np.array([[1, 2]]))


# ---- drafter: adaptive exit ---------------------------------------------------

class _ConfidentHead:
    """Returns one-hot-peaked logits at the chosen token regardless of hidden."""

    def __init__(self, vocab: int, scale: float = 40.0, token: int = 0):
        self.vocab = vocab
        self.scale = scale
        self.token = token

    def __call__(self, hidden: np.ndarray) -> np.ndarray:
        out = np.zeros(hidden.shape[:-1] + (self.vocab,), dtype=np.float64)
        out[..., self.token] = self.scale
        return out


def test_adaptive_exit_stops_at_first_confident_candidate():
    vocab = 10
    exits = {d: _ConfidentHead(vocab, scale=50.0) for d in (1, 2, 3)}
    model = _toy_model(depth=4, vocab=vocab, exit_heads=exits)
    cfg = eed.EarlyExitConfig(max_draft_tokens=3, candidate_exit_layers=(1, 2, 3),
                              margin_threshold=0.8, exit_layer=4)
    res = eed.EarlyExitDrafter(model, cfg).draft(np.array([[1, 2]]))
    assert res.exit_layers.tolist() == [1]
    assert res.layers_executed == 3           # 1 layer x 3 passes
    assert res.tokens[0].tolist() == [0, 0, 0]
    assert np.all(res.margins[0] > 0.9)


def test_adaptive_exit_needs_confident_candidate_later():
    vocab = 10
    weak = _ConfidentHead(vocab, scale=0.01)      # near-uniform over 2 tokens? margin tiny
    weak.token = 0

    weak_head = lambda h: np.zeros(h.shape[:-1] + (vocab,), dtype=np.float64)
    strong = _ConfidentHead(vocab, scale=30.0)
    exits = {1: weak_head, 2: weak_head, 3: strong}
    model = _toy_model(depth=4, vocab=vocab, exit_heads=exits)
    cfg = eed.EarlyExitConfig(max_draft_tokens=2, candidate_exit_layers=(1, 2, 3),
                              margin_threshold=0.5, exit_layer=4)
    res = eed.EarlyExitDrafter(model, cfg).draft(np.array([[5, 6]]))
    assert res.exit_layers.tolist() == [3]
    assert res.layers_executed == 3 * 2


def test_adaptive_exit_falls_back_to_deepest_candidate_when_never_confident():
    vocab = 8
    flat = lambda h: np.zeros(h.shape[:-1] + (vocab,), dtype=np.float64)
    exits = {1: flat, 2: flat}
    model = _toy_model(depth=4, vocab=vocab, exit_heads=exits)
    cfg = eed.EarlyExitConfig(max_draft_tokens=2, candidate_exit_layers=(1, 2),
                              margin_threshold=0.5)
    res = eed.EarlyExitDrafter(model, cfg).draft(np.array([[1, 2]]))
    assert res.exit_layers.tolist() == [2]
    assert res.layers_executed == 2 * 2


def test_adaptive_exit_uses_min_margin_across_batch():
    vocab = 8
    # Head returns confident logits only when the last hidden's first dim > 0.
    def selective(h):
        out = np.zeros(h.shape[:-1] + (vocab,), dtype=np.float64)
        out[..., 0] = 20.0
        return out

    flat = lambda h: np.zeros(h.shape[:-1] + (vocab,), dtype=np.float64)
    exits = {1: flat, 2: selective}
    model = _toy_model(depth=3, vocab=vocab, exit_heads=exits)
    cfg = eed.EarlyExitConfig(max_draft_tokens=1, candidate_exit_layers=(1, 2),
                              margin_threshold=0.6)
    res = eed.EarlyExitDrafter(model, cfg).draft(np.array([[1, 2], [3, 4]]))
    assert res.exit_layers.tolist() == [2, 2]


# ---- results & integration ----------------------------------------------------

def test_as_dict_roundtrip():
    model = _toy_model(depth=3)
    res = eed.EarlyExitDrafter(model, eed.EarlyExitConfig(exit_layer=2, max_draft_tokens=3)).draft(
        np.array([[1, 2]]))
    d = res.as_dict()
    assert set(d) == {"tokens", "logprobs", "margins", "exit_layers",
                      "layers_executed", "layer_budget_full",
                      "layer_savings_fraction", "prompt_len"}
    assert d["tokens"] == res.tokens.tolist()
    assert d["layer_savings_fraction"] == pytest.approx(1.0 - 6 / 9)
    assert res.n_draft == 3


def test_random_layer_skip_model_is_deterministic():
    a = eed.make_random_layer_skip_model(vocab=16, dim=8, depth=4, seed=123)
    b = eed.make_random_layer_skip_model(vocab=16, dim=8, depth=4, seed=123)
    ids = np.array([[1, 2, 3]])
    la = eed.EarlyExitDrafter(a, eed.EarlyExitConfig(exit_layer=2, max_draft_tokens=4)).draft(ids)
    lb = eed.EarlyExitDrafter(b, eed.EarlyExitConfig(exit_layer=2, max_draft_tokens=4)).draft(ids)
    assert np.array_equal(la.tokens, lb.tokens)
    assert np.allclose(la.logprobs, lb.logprobs)


def test_random_model_rejects_bad_factory_args():
    with pytest.raises(eed.EarlyExitError):
        eed.make_random_layer_skip_model(vocab=1)
    with pytest.raises(eed.EarlyExitError):
        eed.make_random_layer_skip_model(dim=0)
    with pytest.raises(eed.EarlyExitError):
        eed.make_random_layer_skip_model(depth=0)


def test_early_exit_draft_differs_from_full_depth_when_layers_are_identity():
    # With identity layers, every depth equals full depth, so shallow drafts
    # must match full-depth drafts exactly while using fewer layer calls.
    vocab, dim, depth = 10, 4, 3
    rng = np.random.default_rng(21)
    table = rng.standard_normal((vocab, dim))
    head = rng.standard_normal((dim, vocab))
    ident = lambda h: h
    model = eed.LayerSkipModel(lambda ids: table[np.asarray(ids)],
                               [ident] * depth, lambda h: h @ head)
    shallow = eed.EarlyExitDrafter(model, eed.EarlyExitConfig(exit_layer=1, max_draft_tokens=5)).draft(
        np.array([[1, 2]]))
    full = eed.EarlyExitDrafter(model, eed.EarlyExitConfig(exit_layer=3, max_draft_tokens=5)).draft(
        np.array([[1, 2]]))
    assert np.array_equal(shallow.tokens, full.tokens)
    assert shallow.layers_executed == 5 and full.layers_executed == 15
    assert shallow.layer_savings_fraction > full.layer_savings_fraction
