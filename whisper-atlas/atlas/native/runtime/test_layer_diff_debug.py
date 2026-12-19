"""Tests for the layer-by-layer diff debugger (ATLAS3-077)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import layer_diff_debug as ld  # noqa: E402


def trace(seed, n=4, shape=(3, 8)):
    rng = np.random.default_rng(seed)
    return {f"layer.{i}": rng.standard_normal(shape) for i in range(n)}


# ---- per-layer stats -----------------------------------------------------------

def test_identical_traces_have_zero_diff():
    t = trace(1)
    stats = ld.diff_layers(t, {k: v.copy() for k, v in t.items()})
    assert all(s["max_abs"] == 0.0 and s["rel_l2"] == 0.0 for s in stats)


def test_stats_follow_execution_order():
    t = trace(2)
    order = ["layer.2", "layer.0", "layer.3", "layer.1"]
    stats = ld.diff_layers(t, t, order=order)
    assert [s["layer"] for s in stats] == order


def test_max_abs_matches_manual_value():
    r = {"a": np.zeros((2, 2))}
    c = {"a": np.array([[0.0, 0.5], [-2.0, 0.1]])}
    s = ld.diff_layers(r, c)[0]
    assert s["max_abs"] == pytest.approx(2.0)
    assert s["mean_abs"] == pytest.approx((0 + 0.5 + 2.0 + 0.1) / 4)


def test_rel_l2_matches_manual_value():
    r = {"a": np.array([3.0, 4.0])}           # norm 5
    c = {"a": np.array([3.0, 0.0])}           # diff (0, 4) -> norm 4
    assert ld.diff_layers(r, c)[0]["rel_l2"] == pytest.approx(0.8)


def test_rel_l2_zero_reference_uses_candidate_norm():
    r = {"a": np.zeros(3)}
    c = {"a": np.array([0.0, 3.0, 4.0])}
    assert ld.diff_layers(r, c)[0]["rel_l2"] == pytest.approx(5.0)


def test_layer_name_mismatch_rejected():
    with pytest.raises(ld.DiffError, match="layer names"):
        ld.diff_layers({"a": np.zeros(2)}, {"b": np.zeros(2)})


def test_shape_mismatch_rejected():
    with pytest.raises(ld.DiffError, match="shape"):
        ld.diff_layers({"a": np.zeros((2, 2))}, {"a": np.zeros((2, 3))})


# ---- divergence search --------------------------------------------------------------

def test_first_divergence_finds_injected_layer():
    t = trace(3, n=5)
    c = {k: v.copy() for k, v in t.items()}
    c["layer.2"] = c["layer.2"] + 0.5
    c["layer.4"] = c["layer.4"] + 0.5
    stats = ld.diff_layers(t, c)
    assert ld.first_divergence(stats, tol=1e-3) == "layer.2"


def test_first_divergence_none_when_within_tolerance():
    t = trace(4)
    c = {k: v + 1e-6 for k, v in t.items()}
    assert ld.first_divergence(ld.diff_layers(t, c), tol=1e-3) is None


def test_first_divergence_respects_order():
    t = trace(5, n=3)
    c = {k: v.copy() for k, v in t.items()}
    c["layer.1"] = c["layer.1"] + 1.0
    stats = ld.diff_layers(t, c, order=["layer.1", "layer.0", "layer.2"])
    assert ld.first_divergence(stats, tol=0.1) == "layer.1"


def test_first_divergence_rejects_negative_tol():
    with pytest.raises(ld.DiffError):
        ld.first_divergence([], tol=-1.0)


def test_tolerance_boundary_is_strict():
    stats = [{"layer": "x", "max_abs": 0.001, "mean_abs": 0, "rel_l2": 0}]
    assert ld.first_divergence(stats, tol=0.001) is None
    assert ld.first_divergence(stats, tol=0.0009) == "x"


# ---- logits -------------------------------------------------------------------------

def test_identical_logits_agree_fully():
    x = np.array([0.1, 2.0, -1.0, 0.5])
    d = ld.diff_logits(x, x.copy(), k=2)
    assert d["max_abs"] == 0.0
    assert d["top1_match"] is True
    assert d["topk_overlap"] == 1.0
    assert d["kl_ref_cand"] == pytest.approx(0.0, abs=1e-12)


def test_top1_mismatch_detected():
    r = np.array([0.0, 5.0, 1.0])
    c = np.array([0.0, 1.0, 5.0])
    d = ld.diff_logits(r, c, k=1)
    assert d["top1_match"] is False


def test_topk_overlap_counts_shared_members():
    r = np.array([9.0, 8.0, 7.0, 0.0, 0.0])
    c = np.array([9.0, 0.0, 7.0, 8.0, 0.0])   # top-3 ref {0,1,2}, cand {0,2,3}
    d = ld.diff_logits(r, c, k=3)
    assert d["topk_overlap"] == pytest.approx(2 / 3)


def test_kl_is_positive_for_different_distributions():
    r = np.array([2.0, 0.0, -1.0])
    c = np.array([0.0, 2.0, -1.0])
    assert ld.diff_logits(r, c)["kl_ref_cand"] > 0


def test_kl_matches_manual_value():
    r = np.log(np.array([0.5, 0.5]))
    c = np.log(np.array([0.25, 0.75]))
    expect = 0.5 * np.log(0.5 / 0.25) + 0.5 * np.log(0.5 / 0.75)
    assert ld.diff_logits(r, c, k=1)["kl_ref_cand"] == pytest.approx(expect, rel=1e-9)


def test_logit_shape_mismatch_rejected():
    with pytest.raises(ld.DiffError):
        ld.diff_logits(np.zeros(4), np.zeros(5))


def test_empty_logits_rejected():
    with pytest.raises(ld.DiffError, match="empty"):
        ld.diff_logits(np.array([]), np.array([]))


def test_k_out_of_range_rejected():
    with pytest.raises(ld.DiffError, match="k must"):
        ld.diff_logits(np.zeros(4), np.zeros(4), k=0)


# ---- report -------------------------------------------------------------------------

def test_report_agrees_for_identical_runs():
    t = trace(6)
    logits = np.array([0.1, 3.0, -2.0])
    rep = ld.report(t, t, logits, logits.copy(), tol=1e-6)
    assert rep["agree"] is True
    assert rep["first_divergent_layer"] is None
    assert len(rep["layers"]) == len(t)


def test_report_pinpoints_bad_layer_and_disagrees():
    t = trace(7, n=4)
    c = {k: v.copy() for k, v in t.items()}
    c["layer.3"] = c["layer.3"] * 2.0
    logits = np.array([0.1, 3.0, -2.0])
    rep = ld.report(t, c, logits, logits.copy(), tol=1e-3)
    assert rep["first_divergent_layer"] == "layer.3"
    assert rep["agree"] is False


def test_report_is_json_serialisable():
    import json
    t = trace(8, n=2)
    logits = np.array([1.0, 2.0])
    rep = ld.report(t, t, logits, logits, tol=1e-3)
    json.dumps(rep)


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-077-R2 PASS")
    raise SystemExit(code)
