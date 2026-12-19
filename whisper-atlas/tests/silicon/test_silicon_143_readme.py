import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_silicon_125_cli_compress import write_safetensors

DOC = ROOT / "docs" / "README_V2_DRAFT.md"


def run_example(code, folder, suffix=""):
    result = subprocess.run([sys.executable, "-c", code + "\n" + suffix], cwd=folder,
                            env={**os.environ, "PYTHONPATH": str(ROOT)},
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_documented_native_example_matches_cpu_attention(tmp_path):
    examples = re.findall(r"```python\n(.*?)```", DOC.read_text(), flags=re.S)
    stdout = run_example(examples[0], tmp_path, 'import json; print(json.dumps(output.cpu().tolist()))')
    actual = torch.tensor(json.loads(stdout.splitlines()[-1]))
    q = torch.arange(8 * 32, dtype=torch.float64).reshape(1, 8, 32) / 256
    k = torch.arange(2 * 7 * 32, dtype=torch.float64).reshape(1, 2, 7, 32) / 512
    v = k.sin()
    k, v = k.repeat_interleave(4, dim=1), v.repeat_interleave(4, dim=1)
    scores = torch.matmul(q.unsqueeze(2), k.transpose(-1, -2)) / 32**0.5
    expected = torch.matmul(scores.softmax(-1), v).squeeze(2)
    torch.testing.assert_close(actual, expected.float(), rtol=3e-5, atol=3e-5)
    assert "GQA (1, 8, 32)" in stdout


def test_documented_codec_example_preserves_real_files_and_measured_numbers(tmp_path):
    original = write_safetensors(tmp_path / "weights.safetensors", exhaustive=False)
    examples = re.findall(r"```python\n(.*?)```", DOC.read_text(), flags=re.S)
    stdout = run_example(examples[1], tmp_path)
    assert "LOSSLESS" in stdout
    assert (tmp_path / "restored.safetensors").read_bytes() == original
    assert (tmp_path / "weights.safetensors").read_bytes() == original
    measured = json.loads((ROOT / "benchmarks" / "ptx_cache_bench_result.json").read_text())
    doc = DOC.read_text()
    for metric in ("compile_or_disk_read_ms", "startup_ms", "process_wall_ms"):
        for mode in ("cold", "warm"):
            assert str(measured["median"][mode][metric]) in doc


def main() -> int:
    code = pytest.main([__file__, "-q", "-s"])
    if code == 0:
        print("SILICON-143 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
