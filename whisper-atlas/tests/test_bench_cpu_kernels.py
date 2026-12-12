import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from bench_cpu_kernels import main, run_benchmark  # noqa: E402


def test_benchmark_report_is_complete_and_honest():
    report = run_benchmark(reps=3)
    assert report["ticket"] == "ATLAS-123"
    cpu = report["cpu"]
    assert cpu["cpu_count"] and cpu["machine"] and cpu["python"]
    assert "ffi_available" in report["backend"]
    f32, q8 = report["models"]["f32"], report["models"]["q8_0"]
    assert f32["bytes"] > q8["bytes"] > 0
    for m in (f32, q8):
        assert m["load_ms_median"] > 0
        assert m["ram_mb_after_load"] > 0
        if report["backend"]["ffi_available"]:
            assert m["prompt_tok_s"] and m["prompt_tok_s"] > 0
            assert m["decode_tok_s"] and m["decode_tok_s"] > 0
            assert m["throughput_unavailable_reason"] is None
        else:
            assert m["prompt_tok_s"] is None and m["decode_tok_s"] is None
            assert "ATLAS-117" in m["throughput_unavailable_reason"]


def test_main_emits_parseable_json_and_writes_file(tmp_path, capsys):
    out = tmp_path / "bench.json"
    assert main(["--reps", "2", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    start, end = text.index("{"), text.rindex("}") + 1
    parsed = json.loads(text[start:end])
    assert parsed["benchmark"] == "atlas_cpu_kernels"
    assert json.loads(out.read_text(encoding="utf-8")) == parsed
    assert "ATLAS-123 PASS" in text


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("ATLAS-123 PASS: benchmark JSON honest (measured load/RAM, tok/s or explicit null)")
    raise SystemExit(rc)
