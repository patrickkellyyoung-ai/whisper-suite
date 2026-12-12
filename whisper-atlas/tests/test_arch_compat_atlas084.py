"""Tests for atlas.arch.compat (ATLAS-084). Pass token: ATLAS-084 PASS"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from atlas.arch.compat import (  # noqa: E402
    LADDER, CompatError, ModelFacts, evaluate, render_table,
)
from atlas.arch.matrix import CompatMatrix  # noqa: E402
from atlas.interfaces import CompatibilityLevel as L  # noqa: E402

ARCHS = ("llama", "qwen2")
DTS = ("F32", "F16", "Q8_0")
BES = ("cpu", "cuda")


def matrix():
    m = CompatMatrix()
    for d in ("Q8_0", "F32"):
        m.record(format="gguf", arch="llama", dtype=d, backend="cpu", verified=True, note="golden")
    return m


def run(m="default", **kw):
    base = dict(model_id="m1", format="gguf", parsed=True, architecture="llama",
                tensor_dtypes=["Q8_0", "F32"], backend="cpu")
    base.update(kw)
    return evaluate(ModelFacts(**base), supported_architectures=ARCHS, supported_dtypes=DTS,
                    supported_backends=BES, matrix=matrix() if m == "default" else m)


def test_full_ladder_verified_is_supported():
    ev = run()
    assert ev.supported and ev.reached is L.INFERENCE_VERIFIED
    assert [s.stage for s in ev.stages] == [l.value for l in LADDER]
    assert all(s.passed for s in ev.stages) and ev.failure_stage is None


def test_not_discovered():
    ev = run(discovered=False, discover_error="E:\\models\\x.gguf does not exist")
    assert ev.failure_stage == "DISCOVERED" and ev.reached is None and not ev.supported
    assert "does not exist" in ev.failure_reason and "rescan" in ev.explanation
    assert len(ev.stages) == 6 and not any(s.passed for s in ev.stages)


def test_parse_failure_carries_exact_reason():
    ev = run(parsed=False, parse_error="bad magic b'RIFF'")
    assert ev.failure_stage == "PARSED" and ev.reached is L.DISCOVERED
    assert ev.failure_reason == "bad magic b'RIFF'"


def test_unsupported_arch_is_actionable_with_suggestion():
    ev = run(architecture="llama2")
    assert ev.failure_stage == "ARCHITECTURE_RECOGNIZED" and not ev.supported
    assert "'llama2'" in ev.failure_reason
    assert "llama, qwen2" in ev.explanation and "Closest supported architecture: llama" in ev.explanation


def test_unsupported_arch_without_near_match_lists_supported():
    ev = run(architecture="mamba")
    assert "Closest" not in ev.explanation and "llama, qwen2" in ev.explanation


def test_missing_architecture():
    ev = run(architecture=None)
    assert ev.failure_stage == "ARCHITECTURE_RECOGNIZED" and "no architecture" in ev.failure_reason


def test_unsupported_quant_is_actionable():
    ev = run(tensor_dtypes=["Q8_0", "Q2_K", "IQ3_XS"])
    assert ev.failure_stage == "TENSORS_SUPPORTED" and ev.reached is L.ARCHITECTURE_RECOGNIZED
    assert "IQ3_XS" in ev.failure_reason and "Q2_K" in ev.failure_reason
    assert "Re-quantize" in ev.explanation and "Q8_0" in ev.explanation and "F16" in ev.explanation


def test_no_tensors_reported():
    assert run(tensor_dtypes=[]).failure_stage == "TENSORS_SUPPORTED"


def test_case_insensitive_matching():
    ev = run(architecture="LLaMA", tensor_dtypes=["q8_0"], backend="CPU")
    assert ev.supported


def test_unknown_backend():
    ev = run(backend="rocm")
    assert ev.failure_stage == "BACKEND_SUPPORTED" and "cpu, cuda" in ev.explanation


def test_recognized_but_unverified_is_never_supported():
    # qwen2 passes stages 1-5 but has no recorded run.
    ev = run(architecture="qwen2")
    assert ev.reached is L.BACKEND_SUPPORTED and ev.supported is False
    assert ev.failure_stage == "INFERENCE_VERIFIED" and "untested" in ev.failure_reason
    assert "NOT reported as supported" in ev.explanation


def test_partial_verification_not_enough():
    m = CompatMatrix()
    m.record(format="gguf", arch="llama", dtype="Q8_0", backend="cpu", verified=True)
    ev = run(m=m)  # F32 never verified
    assert not ev.supported and "F32" in ev.failure_reason and "Q8_0" not in ev.failure_reason


def test_failed_run_blocks_support_and_regression_revokes():
    m = matrix()
    m.record(format="gguf", arch="llama", dtype="F32", backend="cpu", verified=False, note="logits drift")
    ev = run(m=m)
    assert not ev.supported and "logits drift" in ev.failure_reason


def test_no_matrix_means_never_verified():
    ev = run(m=None)
    assert ev.failure_stage == "INFERENCE_VERIFIED" and not ev.supported


def test_blank_model_id_rejected():
    try:
        evaluate(ModelFacts(model_id="  "), supported_architectures=ARCHS,
                 supported_dtypes=DTS, supported_backends=BES)
    except CompatError:
        return
    raise AssertionError("expected CompatError")


def test_to_dict_json_and_report_bridge():
    ev = run(tensor_dtypes=["Q2_K"])
    d = json.loads(json.dumps(ev.to_dict()))
    assert d["supported"] is False and d["reached"] == "ARCHITECTURE_RECOGNIZED"
    assert len(d["stages"]) == 6
    rep = ev.to_report("gguf", "llama")
    assert rep.level is L.ARCHITECTURE_RECOGNIZED and rep.supported is False and rep.reasons


def test_render_table_shows_each_stage_and_explanation():
    out = render_table(run(architecture="mamba"))
    for l in LADDER:
        assert l.value in out
    assert "-> Supported architectures" in out


def main() -> int:
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as exc:  # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(exc))
    if fails:
        print(f"{fails} failed")
        return 1
    print("ATLAS-084 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
