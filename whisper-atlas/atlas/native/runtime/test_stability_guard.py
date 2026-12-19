"""Tests for NaN/Inf activation guard & numerical stability telemetry (ATLAS3-073)."""

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import stability_guard as sg  # noqa: E402


def test_tensor_stats_basic_nested_and_numpy():
    s = sg.tensor_stats([1.0, -2.0, 3.0, 0.0], name="x")
    assert s.name == "x" and s.count == 4
    assert s.n_nan == 0 and s.n_inf == 0 and s.n_zero == 1 and s.n_finite == 4
    assert s.minimum == -2.0 and s.maximum == 3.0
    assert math.isclose(s.mean, 0.5, rel_tol=1e-12)
    expected_std = math.sqrt(3.25)
    assert math.isclose(s.std, expected_std, rel_tol=1e-12)
    assert s.abs_max == 3.0
    assert math.isclose(s.l2_norm, math.sqrt(14.0), rel_tol=1e-12)
    assert s.finite
    assert s.flags == []
    assert s.as_dict()["max"] == 3.0

    nested = sg.tensor_stats([[1.0, 2.0], [3.0, 4.0]], name="m")
    assert nested.count == 4 and nested.mean == 2.5
    assert nested.maximum == 4.0 and nested.abs_max == 4.0

    scalar = sg.tensor_stats(5.0, name="s")
    assert scalar.count == 1 and scalar.mean == 5.0 and scalar.l2_norm == 5.0

    np = pytest.importorskip("numpy")
    arr = sg.tensor_stats(np.array([[1.0, -1.0], [2.0, -2.0]], dtype="float32"), name="a")
    assert arr.count == 4 and arr.abs_max == 2.0


def test_nonfinite_and_flag_detection():
    vals = [float("nan"), float("inf"), float("-inf"), 1.0, 0.0]
    s = sg.tensor_stats(vals, name="bad")
    assert s.count == 5 and s.n_nan == 1 and s.n_inf == 2
    assert s.n_finite == 2 and s.n_zero == 1
    assert s.minimum == 0.0 and s.maximum == 1.0
    assert math.isclose(s.mean, 0.5, rel_tol=1e-12)
    assert not s.finite
    assert "nan" in s.flags and "inf" in s.flags

    empty = sg.tensor_stats([], name="e")
    assert empty.count == 0 and empty.finite and empty.minimum == 0.0
    assert "empty" in empty.flags
    assert sg.tensor_stats([[], []], name="e2").count == 0

    zeros = sg.tensor_stats([0.0, 0.0, 0.0], name="z")
    assert "all_zero" in zeros.flags and zeros.finite

    huge = sg.tensor_stats([20000.0, -1.0], name="h")
    assert "overflow_risk" in huge.flags
    tiny = sg.tensor_stats([1e-9, 0.0], name="t")
    assert "underflow_risk" in tiny.flags

    all_nan = sg.tensor_stats([float("nan"), float("nan")], name="n")
    assert all_nan.n_finite == 0 and all_nan.mean == 0.0 and all_nan.l2_norm == 0.0
    assert "nan" in all_nan.flags


def test_first_nonfinite_index_paths():
    assert sg.first_nonfinite_index([1.0, 2.0]) is None
    assert sg.first_nonfinite_index([[1.0, 2.0], [3.0, float("inf")]]) == (1, 1)
    assert sg.first_nonfinite_index([[float("nan")]]) == (0, 0)
    assert sg.first_nonfinite_index(5.0) is None


def test_policy_validation_and_bad_inputs():
    sg.GuardPolicy().validate()
    sg.GuardPolicy(mode=sg.MODE_SANITIZE).validate()
    sg.GuardPolicy(mode=sg.MODE_CLAMP, clamp_abs=10.0).validate()
    with pytest.raises(sg.GuardError):
        sg.GuardPolicy(mode="explode").validate()
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(sg.GuardError):
            sg.GuardPolicy(mode=sg.MODE_CLAMP, clamp_abs=bad).validate()
    with pytest.raises(sg.GuardError):
        sg.tensor_stats(["not-a-number"])
    with pytest.raises(sg.GuardError):
        sg.tensor_stats({"a": 1})
    with pytest.raises(sg.GuardError):
        sg.tensor_stats([1.0, True])
    with pytest.raises(sg.GuardError):
        sg.stability_guard([1.0], name="", policy=sg.GuardPolicy())


def test_raise_mode_reports_first_index():
    policy = sg.GuardPolicy(mode=sg.MODE_RAISE)
    with pytest.raises(sg.NumericalInstabilityError) as excinfo:
        sg.stability_guard([[1.0, 2.0], [float("nan"), 3.0]], name="attn",
                           policy=policy)
    exc = excinfo.value
    assert exc.name == "attn"
    assert exc.first_index == (1, 0)
    assert exc.stats.n_nan == 1
    assert "attn" in str(exc) and "[1][0]" in str(exc)
    assert exc.as_dict()["first_index"] == [1, 0]
    assert exc.as_dict()["stats"]["n_nan"] == 1

    clean = sg.stability_guard([1.0, 2.0], name="ok", policy=policy)
    assert not clean.triggered and clean.action == "none"
    assert clean.replaced_nonfinite == 0 and clean.clamped == 0


def test_sanitize_mode_nested_and_counts():
    policy = sg.GuardPolicy(mode=sg.MODE_SANITIZE)
    vals = [[float("nan"), 2.0], [float("inf"), float("-inf")]]
    res = sg.stability_guard(vals, name="ff", policy=policy)
    assert res.triggered and res.action == "sanitize"
    assert res.replaced_nonfinite == 3
    assert res.clamped == 0
    assert res.values == [[0.0, 2.0], [0.0, 0.0]]
    assert res.stats.n_nan == 1 and res.stats.n_inf == 2
    assert res.output_stats.finite and res.output_stats.count == 4
    d = res.as_dict()
    assert d["action"] == "sanitize" and d["replaced_nonfinite"] == 3

    clean = sg.stability_guard([1.0, -2.0], name="ok", policy=policy)
    assert not clean.triggered and clean.action == "none"
    assert clean.values == [1.0, -2.0]


def test_clamp_mode_bounds_and_counts():
    policy = sg.GuardPolicy(mode=sg.MODE_CLAMP, clamp_abs=10.0)
    vals = [float("inf"), float("-inf"), float("nan"), 3.5, -20.0, 20.0]
    res = sg.stability_guard(vals, name="out", policy=policy)
    assert res.values == [10.0, -10.0, 0.0, 3.5, -10.0, 10.0]
    assert res.replaced_nonfinite == 3
    assert res.clamped == 2
    assert res.triggered and res.action == "clamp"
    assert res.output_stats.finite and res.output_stats.abs_max == 10.0

    # Finite outliers alone trigger clamping.
    res2 = sg.stability_guard([100.0, 1.0], name="f", policy=policy)
    assert res2.values == [10.0, 1.0]
    assert res2.clamped == 1 and res2.replaced_nonfinite == 0
    assert res2.triggered and res2.action == "clamp"
    # Within bounds -> untouched
    res3 = sg.stability_guard([-9.0, 9.0], name="in", policy=policy)
    assert res3.values == [-9.0, 9.0] and not res3.triggered
    assert res3.action == "none" and res3.clamped == 0
    # Default clamp matches FP16 max
    default = sg.stability_guard([float("inf")],
                                 policy=sg.GuardPolicy(mode=sg.MODE_CLAMP))
    assert default.values == [65504.0]


def test_activation_guard_raise_records_failure():
    guard = sg.ActivationGuard(sg.GuardPolicy(mode=sg.MODE_RAISE))
    assert guard.healthy
    with pytest.raises(sg.NumericalInstabilityError):
        guard.check("block.0.attn", [1.0, float("nan"), float("inf")])
    assert not guard.healthy
    summary = guard.telemetry.summary()
    assert summary["total_calls"] == 1
    assert summary["nonfinite_events"] == 1
    assert summary["total_nonfinite"] == 2
    assert summary["layers_affected"] == {"block.0.attn": 1}
    assert summary["worst_layer"] == "block.0.attn"
    assert summary["first_failure"]["name"] == "block.0.attn"
    assert summary["first_failure"]["action"] == "raise"
    history = guard.telemetry.history()
    assert len(history) == 1 and history[0]["triggered"] is True
    assert history[0]["finite_after"] is False
    snap = guard.snapshot()
    assert snap["policy"]["mode"] == "raise"
    assert snap["telemetry"]["healthy"] is False


def test_activation_guard_check_layers_telemetry_and_reset():
    guard = sg.ActivationGuard(sg.GuardPolicy(mode=sg.MODE_SANITIZE))
    results = guard.check_layers({
        "embed": [[1.0, 2.0], [3.0, -4.0]],
        "attn": [[float("nan"), 1.0]],
        "ffn": [[float("inf"), -10000.0]],
    })
    assert set(results) == {"embed", "attn", "ffn"}
    assert not results["embed"].triggered
    assert results["attn"].replaced_nonfinite == 1
    assert results["ffn"].replaced_nonfinite == 1
    assert guard.healthy is False  # still non-finite seen
    summary = guard.telemetry.summary()
    assert summary["total_calls"] == 3
    assert summary["nonfinite_events"] == 2
    assert summary["total_nonfinite"] == 2
    assert summary["total_replaced"] == 2
    assert summary["layers_affected"] == {"attn": 1, "ffn": 1}
    assert summary["worst_layer"] in ("attn", "ffn")
    assert summary["max_abs_seen"] == 10000.0
    assert summary["first_failure"]["name"] == "attn"
    assert summary["recorded_events"] == 3

    guard.telemetry.reset()
    assert guard.healthy and guard.telemetry.summary()["total_calls"] == 0
    assert guard.telemetry.history() == []
    assert guard.telemetry.summary()["first_failure"] is None

    with pytest.raises(sg.GuardError):
        guard.check("", [1.0])


def test_telemetry_bounded_history():
    tel = sg.StabilityTelemetry(max_history=3)
    policy = sg.GuardPolicy(mode=sg.MODE_SANITIZE)
    for i in range(5):
        res = sg.stability_guard([float("nan"), float(i)], name=f"l{i}", policy=policy)
        tel.record(res)
    summary = tel.summary()
    assert summary["total_calls"] == 5
    assert summary["nonfinite_events"] == 5
    assert summary["recorded_events"] == 3
    names = [e["name"] for e in tel.history()]
    assert names == ["l2", "l3", "l4"]
    assert summary["first_failure"]["name"] == "l0"
    assert summary["worst_layer"] == "l4"
    with pytest.raises(sg.GuardError):
        sg.StabilityTelemetry(max_history=0)
