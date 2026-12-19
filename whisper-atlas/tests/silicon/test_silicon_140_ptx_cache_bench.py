import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "benchmarks" / "ptx_cache_bench.py"
spec = importlib.util.spec_from_file_location("ptx_cache_bench", SCRIPT)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.mark.parametrize("device", [0, 1])
def test_real_cold_warm_processes_kernel_math_and_private_cleanup(device):
    report = bench.run_benchmark(device=device, repeats=1)
    sample = report["samples"][0]
    assert sample["cold"]["cache_present_before"] is False
    assert sample["warm"]["cache_present_before"] is True
    assert sample["cold"]["pid"] != sample["warm"]["pid"]
    assert sample["cold"]["ptx_sha256"] == sample["warm"]["ptx_sha256"]
    for mode in ("cold", "warm"):
        assert sample[mode]["verified_elements"] == 513
        assert sample[mode]["compile_or_disk_read_ms"] > 0
        assert sample[mode]["startup_ms"] > sample[mode]["first_launch_ms"] > 0
        assert report["median"][mode]["startup_ms"] == sample[mode]["startup_ms"]
    assert not Path(sample["cache_file"]).exists()
    print(f"SILICON-140 cuda:{device}: {report['median']}")


def test_actual_cli_persists_measured_json(tmp_path):
    output = tmp_path / "measured.json"
    result = subprocess.run([sys.executable, str(SCRIPT), "--repeats", "1", "--output", str(output)],
                            cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(output.read_text()) == json.loads(result.stdout)
    with pytest.raises(ValueError, match="repeats"):
        bench.run_benchmark(repeats=0)


def main() -> int:
    code = pytest.main([__file__, "-q", "-s"])
    if code == 0:
        print("SILICON-140 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
