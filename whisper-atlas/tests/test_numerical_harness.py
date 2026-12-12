import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.qa.numerical import compare_logits, load_npy, main  # noqa: E402

GOLDEN = ROOT / "fixtures" / "golden_llama_tiny" / "expected_logits_f32.npy"


def test_identical_logits_pass_with_zero_error():
    ref = [[1.0, 2.0, 3.0], [0.5, -1.0, 4.0]]
    r = compare_logits(ref, ref)
    assert r.passed and r.reasons == []
    assert r.max_abs == 0.0 and r.mean_abs == 0.0 and r.relative_err == 0.0
    assert r.top5_agreement == 1.0 and r.top1_agreement == 1.0
    assert r.shape == (2, 3) and r.n_elements == 6 and r.rows_compared == 2


def test_deliberately_perturbed_tensor_fails_harness():
    """Acceptance: a perturbed tensor must FAIL."""
    ref = [[1.0, 2.0, 3.0, 0.0, -1.0], [0.1, 0.2, 0.3, 0.4, 0.5]]
    shifted = [[x + 0.5 for x in row] for row in ref]
    r = compare_logits(shifted, ref)
    assert not r.passed
    assert r.max_abs == pytest.approx(0.5)
    assert any("max_abs" in reason for reason in r.reasons)
    assert any("relative_err" in reason for reason in r.reasons)

    scaled = [[x * -2.0 for x in row] for row in ref]  # sign flip + scale
    r2 = compare_logits(scaled, ref)
    assert not r2.passed and r2.top1_agreement < 1.0

    nan = [[float("nan")] * 5, [0.1] * 5]
    r3 = compare_logits(nan, ref)
    assert not r3.passed and any("NaN" in reason for reason in r3.reasons)


def test_metrics_and_top5_agreement_exact_values():
    ref = [[5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
           [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]]
    cand = [[5.0, 4.0, 3.0, 2.0, 1.0, 9.0],   # top1 changes to index 5
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]]   # identical row
    r = compare_logits(cand, ref, atol=100.0, rtol=100.0, top5_min=0.0)
    assert r.max_abs == pytest.approx(9.0)
    assert r.mean_abs == pytest.approx(9.0 / 12)
    assert r.top5_agreement == pytest.approx(0.5)
    assert r.top1_agreement == pytest.approx(0.5)
    assert r.passed  # tolerances deliberately wide in this metric-check


def test_small_noise_within_tolerance_passes():
    ref = [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]
    cand = [[x + 1e-4 for x in ref[0]]]
    r = compare_logits(cand, ref, atol=1e-3, rtol=1e-3)
    assert r.passed and r.top5_agreement == 1.0


def test_shape_mismatch_and_bad_inputs_raise():
    with pytest.raises(ValueError) as exc:
        compare_logits([[1.0, 2.0]], [[1.0, 2.0, 3.0]])
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        compare_logits([], [])
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        compare_logits([[1.0], [1.0, 2.0]], [[1.0], [1.0, 2.0]])  # ragged
    assert isinstance(exc.value, ValueError)
    with pytest.raises(TypeError) as exc:
        compare_logits([["x"]], [["x"]])
    assert isinstance(exc.value, TypeError)
    with pytest.raises(ValueError) as exc:
        compare_logits([[1.0]], [[1.0]], atol=-1.0)


    assert isinstance(exc.value, ValueError)
def test_load_golden_npy_and_self_compare_passes():
    logits = load_npy(GOLDEN)
    assert isinstance(logits, list) and len(logits) == 1
    assert len(logits[0]) == 5 and len(logits[0][0]) == 256
    assert all(isinstance(x, float) and math.isfinite(x) for x in logits[0][0])
    r = compare_logits(logits, logits)
    assert r.passed and r.max_abs == 0.0 and r.shape == (1, 5, 256)
    assert r.top5_agreement == 1.0 and r.rows_compared == 5


def test_cli_on_golden_vs_golden(tmp_path, capsys):
    assert main([str(GOLDEN), str(GOLDEN)]) == 0
    out = capsys.readouterr().out
    assert "max_abs=0" in out and "PASS" in out
    out_json = tmp_path / "result.json"
    assert main([str(GOLDEN), str(GOLDEN), "--json", str(out_json)]) == 0
    import json
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["passed"] is True and saved["top5_agreement"] == 1.0


def test_numpy_arrays_accepted_when_present():
    np = pytest.importorskip("numpy")
    ref = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    r = compare_logits(ref, ref)
    assert r.passed and r.max_abs == 0.0


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: numerical harness metrics exact, perturbed tensor fails, "
              "golden .npy self-compare passes")
        print("ATLAS-119 PASS: compare_logits reports max_abs/mean_abs/relative_err/top5")
    raise SystemExit(rc)
