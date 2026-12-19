"""WHISP-154 acceptance: honest benchmark runs, checksums agree, JSON schema valid."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

from whisp_vs_py_rust import render_markdown, run_benchmark  # noqa: E402


def test_benchmark_checksums_agree_and_schema():
    report = run_benchmark(reps=2)
    assert report["workload"]["n"] == 200
    assert report["checksums_agree"] is True
    expected = sum(i * i for i in range(1, 201)) % 1_000_000_007
    assert report["checksum"] == expected
    for leg in ("whisper", "python"):
        r = report["results"][leg]
        assert r["median_ms"] and r["median_ms"] > 0 and r["checksum"] == expected
    rust = report["results"]["rust"]
    if rust["median_ms"] is not None:
        assert rust["checksum"] == expected
    else:
        assert rust["unavailable_reason"]  # honest unavailable, never fabricated timings
    md = render_markdown(report)
    assert "Whisper vs Python vs Rust" in md and "whisper" in md and "python" in md
    assert report["ranking_fastest_first"] == sorted(
        [k for k, v in report["results"].items() if v["median_ms"] is not None],
        key=lambda k: report["results"][k]["median_ms"])


def test_cli_emits_json_and_writes_out(tmp_path):
    out = tmp_path / "report.json"
    proc = subprocess.run([sys.executable, str(ROOT / "benchmarks" / "whisp_vs_py_rust.py"),
                           "--reps", "2", "--out", str(out)],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=900,
                          stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr[-1500:]
    assert "WHISP-154 PASS" in proc.stdout
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["benchmark"] == "whisp_vs_py_vs_rust" and saved["checksums_agree"] is True


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: Whisper/Python/Rust checksums agree; honest JSON+Markdown report published")
        print("WHISP-154 PASS: honest cross-language comparison")
    raise SystemExit(rc)
