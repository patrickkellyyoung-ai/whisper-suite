# ATLAS-438: Phase 2 benchmark harness tests.
#
# Runs the real harness (ATLAS workloads measured; llama.cpp side
# honestly detected) and validates the reproducible JSON report
# schema: hardware metadata, finite positive throughputs, forward
# tok/s + TTFT figures, MoE gather rate, and an honest llama.cpp
# availability record (never fabricated competitor numbers).
#
# Run: python tests/qa/test_bench_phase2.py
from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bench_phase2_vs_llamacpp import find_llamacpp, render_markdown, run_benchmark  # noqa: E402


def check_report(report: dict) -> None:
    assert report["generated_at_unix"] > 0
    hw = report["hardware"]
    assert hw["cpu"] and hw["python"] and hw["numpy"], hw
    workloads = {w["name"]: w for w in report["workloads"]}
    # Dequant throughput rows for the six reference formats.
    for fmt in ("Q4_0", "Q5_0", "Q8_0", "Q4_K", "Q6_K", "IQ4_NL"):
        w = workloads[f"dequant-{fmt}"]
        assert w["kind"] == "dequant" and w["throughput_mb_s"] > 0 and math.isfinite(w["throughput_mb_s"]), w
    # Forward rows with tok/s + TTFT and golden-consistent first tokens.
    for fmt in ("F32", "Q8_0", "Q4_0"):
        w = workloads[f"forward-{fmt}"]
        assert w["decode_tps"] > 0 and w["ttft_ms"] > 0, w
    assert workloads["forward-F32"]["generate_first_token"] == 14
    assert workloads["forward-Q8_0"]["generate_first_token"] == 14
    # MoE gather workload.
    moe = workloads["moe-gather"]
    assert moe["experts_per_s"] > 0 and moe["median_ms"] > 0
    # llama.cpp column is honest: availability matches detection.
    ll = report["llamacpp"]
    assert ll["available"] == find_llamacpp()["available"]
    if not ll["available"]:
        assert ll["reason"] and "not fabricated" in ll["reason"]
        assert ll["results"] == []
    # Markdown renders the same measured figures.
    md = render_markdown(report)
    assert "tok/s" in md and "MB/s" in md and "llama.cpp" in md


def test_benchmark_report_schema_and_reproducibility():
    first = run_benchmark(reps=2)
    check_report(first)
    second = run_benchmark(reps=2)
    check_report(second)
    # Reproducible structure: identical workload roster + hardware.
    assert [w["name"] for w in first["workloads"]] == [w["name"] for w in second["workloads"]]
    assert first["hardware"]["cpu"] == second["hardware"]["cpu"]


def test_cli_writes_json_file():
    import subprocess
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        out = Path(td) / "report.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "benchmarks" / "bench_phase2_vs_llamacpp.py"),
             "--out", str(out), "--reps", "2"],
            cwd=ROOT, capture_output=True, text=True, timeout=900)
        assert proc.returncode == 0, (proc.stdout + proc.stderr)[-1500:]
        assert "ATLAS438_BENCH_OK" in proc.stdout
        report = json.loads(out.read_text(encoding="utf-8"))
        check_report(report)


def test_llamacpp_detection_matches_environment():
    ll = find_llamacpp()
    on_path = shutil.which("llama-bench") or shutil.which("llama-cli")
    import os
    env_bin = os.environ.get("LLAMA_CPP_BIN")
    if not ll["available"]:
        assert on_path is None and not (env_bin and Path(env_bin).is_file()), ll
        assert ll["path"] is None and ll["results"] == []
    else:
        assert ll["path"] and Path(ll["path"]).is_file()


test_benchmark_report_schema_and_reproducibility()
test_cli_writes_json_file()
test_llamacpp_detection_matches_environment()

print("ATLAS-438 PASS: benchmark harness measures ATLAS tok/s/TTFT/throughput + honest llama.cpp availability; JSON reproducible")
print("ATLAS438_BENCH_PHASE2_OK")
