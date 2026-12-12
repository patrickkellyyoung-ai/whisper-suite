"""Tests for atlas.compat_report (ATLAS-017). Pass token: ATLAS-017 PASS"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from atlas.compat_report import (  # noqa: E402
    FAIL, LADDER, NOT_REACHED, PASS, build_ladder, is_honestly_supported,
    render_json, render_table, report_to_dict,
)
from atlas.interfaces import CompatibilityLevel as L, CompatibilityReport  # noqa: E402


def rep(level, supported=True, reasons=None, arch="llama"):
    return CompatibilityReport("gguf", arch, level, supported, reasons or [])


def test_ladder_has_six_stages_in_order():
    assert [s.value for s in LADDER] == [
        "DISCOVERED", "PARSED", "ARCHITECTURE_RECOGNIZED",
        "TENSORS_SUPPORTED", "BACKEND_SUPPORTED", "INFERENCE_VERIFIED"]


def test_recognized_but_unsupported_never_supported_true():
    # Input falsely claims supported=True at every level short of verified.
    for lvl in L:
        if lvl is L.INFERENCE_VERIFIED:
            continue
        r = rep(lvl, supported=True, reasons=["x"])
        assert is_honestly_supported(r) is False
        assert report_to_dict(r)["supported"] is False
        assert json.loads(render_json(r))["supported"] is False
        assert "supported: False" in render_table(r)


def test_verified_is_supported_even_if_input_flag_false():
    r = rep(L.INFERENCE_VERIFIED, supported=False)
    d = report_to_dict(r)
    assert d["supported"] is True and d["claimed_supported"] is False


def test_ladder_statuses_for_mid_level():
    rows = build_ladder(rep(L.ARCHITECTURE_RECOGNIZED, reasons=["dtype Q2_K unsupported"]))
    assert [r["status"] for r in rows] == [PASS, PASS, PASS, FAIL, NOT_REACHED, NOT_REACHED]
    assert rows[3]["reason"] == "dtype Q2_K unsupported"


def test_fully_verified_ladder_all_pass():
    rows = build_ladder(rep(L.INFERENCE_VERIFIED))
    assert all(r["status"] == PASS for r in rows)


def test_json_roundtrip_and_string_level():
    r = rep("PARSED", reasons=["unknown arch"], arch=None)
    d = json.loads(render_json(r))
    assert d["level"] == "PARSED" and d["architecture"] is None
    assert len(d["ladder"]) == 6


def test_table_contains_every_stage_and_reason():
    out = render_table(rep(L.DISCOVERED, reasons=["bad magic"]))
    for s in LADDER:
        assert s.value in out
    assert "bad magic" in out and FAIL in out and NOT_REACHED in out


def test_unknown_level_rejected():
    try:
        report_to_dict(rep("BOGUS"))
    except ValueError as exc:
        assert isinstance(exc, ValueError)
        return
    raise AssertionError("expected ValueError")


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
    print("ATLAS-017 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
