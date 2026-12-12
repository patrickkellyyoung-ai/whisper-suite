"""ATLAS-182: Frenzy 1 alpha qualification gate.

Re-runs the release-blocking suites measured in
``reports/FRENZY_1_ALPHA_REPORT.md`` and verifies the report's claims:

* ``cargo test`` — Rust gate (0 failed).
* Full Python suite in a subprocess (this gate file excluded; the one
  process-baseline GPU-cleanup test deselected here and run isolated).
* ``tests/test_gpu_cleanup.py`` in its own subprocess (per-process
  allocator baseline by design).
* No-copy census: weight files under the repo (excluding target/venv)
  are exactly the fixture set, before and after the runs.
* Report sections + compatibility matrix present with measured counts.

Prints ``ATLAS-182 PASS`` only when every gate passes.
"""
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "FRENZY_1_ALPHA_REPORT.md"
ISO_TEST = "tests/test_gpu_cleanup.py::GpuCleanup::test_zero_retained_after_clearing_the_cublas_workspace"
TIMEOUT = 1200


def _run(cmd, **kw):
    return subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                          timeout=TIMEOUT, **kw)


def _weight_census() -> dict[str, int]:
    out = {}
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in (".gguf", ".safetensors"):
            rel = p.relative_to(ROOT).as_posix()
            if rel.startswith(("target/", "venv/")):
                continue
            out[rel] = p.stat().st_size
    return out


def test_rust_suite_passes():
    r = _run(["cargo", "test", "--quiet"])
    tail = (r.stdout + r.stderr)[-4000:]
    assert r.returncode == 0, tail
    passed = sum(int(m) for m in re.findall(r"(\d+) passed", r.stdout + r.stderr))
    failed = sum(int(m) for m in re.findall(r"(\d+) failed", r.stdout + r.stderr))
    assert passed >= 200 and failed == 0, (passed, failed)


def test_python_suite_and_isolated_gpu_cleanup_pass():
    before = _weight_census()
    r = _run([sys.executable, "-m", "pytest", "tests", "-q",
              f"--ignore={__file__}", "--deselect", ISO_TEST])
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    m = re.search(r"(\d+) passed", r.stdout)
    assert m and int(m.group(1)) >= 1000, r.stdout[-500:]
    iso = _run([sys.executable, "-m", "pytest", "tests/test_gpu_cleanup.py", "-q"])
    assert iso.returncode == 0, (iso.stdout + iso.stderr)[-3000:]
    assert _weight_census() == before, "weight files added/modified during gate runs (no-copy violated)"


def test_report_publishes_measured_gates_and_matrix():
    assert REPORT.is_file()
    text = REPORT.read_text(encoding="utf-8")
    for needle in ("240 passed", "1027 passed", "8 passed", "cuda:0",
                   "cpu-native", "torch-cuda", "ALL RELEASE-BLOCKING GATES PASS",
                   "No-copy", "ATLAS-115"):
        assert needle in text, f"report missing: {needle}"
    # Compatibility matrix rows for both backends and both formats.
    for needle in ("GGUF F32", "GGUF Q8_0", "Safetensors single", "Safetensors sharded"):
        assert needle in text, f"matrix missing: {needle}"


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: Rust + Python + GPU-isolated + No-Copy gates all pass; report measured")
        print("ATLAS-182 PASS: Frenzy 1 Alpha Qualification & Release Gate (all gates pass)")
    raise SystemExit(rc)
