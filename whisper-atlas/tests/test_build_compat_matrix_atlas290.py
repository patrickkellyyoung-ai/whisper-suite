"""Regression checks for honest compatibility generation (ATLAS-290)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_compat_matrix import (
    ARCHITECTURES, BACKENDS, DTYPES, FIXTURES, FORMATS, build_matrix,
    compare_output, render_markdown, run_cell,
)
from atlas.qa.numerical import load_npy


def test_comparison_requires_real_numerical_and_ranking_parity():
    golden = load_npy(ROOT / "fixtures" / "golden_llama_tiny" / "expected_logits_f32.npy")
    assert compare_output(golden[0], golden)["passed"]
    assert compare_output(golden[0][-1], golden)["scope"] == "last-position logits"
    changed = [value + 1 for value in golden[0][-1]]
    assert not compare_output(changed, golden)["passed"]
    for value in (float("nan"), float("inf")):
        changed = list(golden[0][-1])
        changed[0] = value
        assert not compare_output(changed, golden)["passed"]
    with pytest.raises(ValueError, match="shape mismatch"):
        compare_output([1.0, 2.0], golden)
    with pytest.raises(ValueError, match="no logits"):
        compare_output([], golden)


def test_quant_fixture_is_not_mislabeled_packed_q8():
    from atlas.sources.factory import open_tensor_source

    quant = [fixture for fixture in FIXTURES if "q8_0" in fixture.relative_path]
    fixture = next(fixture for fixture in quant if fixture.path.is_file())
    source = open_tensor_source(fixture.path)
    try:
        actual = "+".join(sorted({tensor.dtype for tensor in source.list_tensors()}))
        assert actual == fixture.dtype
        assert "Q8_0" not in actual
    finally:
        source.close()


def test_worker_exit_alone_cannot_verify(monkeypatch):
    def refusal(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 0, json.dumps({
            "status": "UNAVAILABLE", "verified": True, "note": "refused",
        }), "")
    monkeypatch.setattr(subprocess, "run", refusal)
    assert not run_cell(0, BACKENDS[0], 10)["verified"]

    def incomplete(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 0, json.dumps({
            "status": "VERIFIED", "verified": True, "note": "no numerical evidence",
        }), "")
    monkeypatch.setattr(subprocess, "run", incomplete)
    result = run_cell(0, BACKENDS[0], 10)
    assert not result["verified"] and result["status"] == "ERROR"


def test_worker_crash_and_timeout_are_evidence_not_support(monkeypatch):
    def crash(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 99, "", "native failure")
    monkeypatch.setattr(subprocess, "run", crash)
    result = run_cell(0, BACKENDS[0], 10)
    assert result["status"] == "ERROR" and not result["verified"]
    assert result["returncode"] == 99 and result["stderr"] == "native failure"

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 10)
    monkeypatch.setattr(subprocess, "run", timeout)
    result = run_cell(0, BACKENDS[0], 10)
    assert result["status"] == "ERROR" and not result["verified"]
    assert "timed out" in result["note"]


def test_markdown_keeps_failed_and_missing_cells_explicit():
    report = {"generated_at": "test", "verified_count": 0, "total": 1,
              "cells": [{"format": "gguf", "arch": "llama", "dtype": "F32",
                         "backend": "cpu-native", "status": "FAILED",
                         "note": "bad | logits\ntrace"}]}
    text = render_markdown(report)
    assert "FAILED" in text and "bad \\| logits trace" in text
    assert "not a claim about all external models" in text


def test_real_matrix_covers_every_cell_without_promoting_refusals():
    report = build_matrix()
    expected = {(fmt, arch, dtype.lower(), backend)
                for fmt in FORMATS for arch in ARCHITECTURES
                for dtype in DTYPES for backend in BACKENDS}
    actual = {(cell["format"], cell["arch"], cell["dtype"], cell["backend"])
              for cell in report["cells"]}
    assert actual == expected
    assert report["verified_count"] == sum(cell["verified"] for cell in report["cells"])
    for cell in report["cells"]:
        assert cell["note"]
        if cell["verified"]:
            assert cell["status"] == "VERIFIED"
            assert cell["metrics"]["passed"]
            assert cell["metrics"]["max_abs"] <= 1e-4
            assert cell["metrics"]["top1_agreement"] == 1
            assert cell["returncode"] == 0
            assert cell["input_sha256"] and cell["runtime_sha256"]
        if cell["status"] == "UNTESTED":
            assert not cell["verified"] and "command" not in cell
        else:
            assert cell["command"]
            assert cell["status"] in {"VERIFIED", "FAILED", "ERROR", "UNAVAILABLE"}


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("ATLAS_290_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
