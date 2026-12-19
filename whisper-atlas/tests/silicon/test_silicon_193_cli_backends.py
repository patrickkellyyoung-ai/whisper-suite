"""SILICON-193: strict flag handling and real CPU/Vulkan/DX12 execution."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.cli_backends import build_parser, main, select_backend
from atlas.silicon.universal_router import BackendUnavailable
from atlas.silicon.wgpu_driver import WgpuComputeDriver


@pytest.mark.parametrize("args", [
    ["--backend", "invalid"], ["--gpu-adapter", "-1"],
    ["--gpu-adapter", "1.5"], ["--gpu-adapter", "nvidia"],
])
def test_invalid_flags_fail(args):
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(args)
    assert exc.value.code == 2


def test_cpu_and_invalid_selection():
    selected = select_backend("cpu")
    np.testing.assert_array_equal(selected.vector_add([1, -5], [2, 8]), [3, 3])
    with pytest.raises(ValueError, match="cannot be used"):
        select_backend("cpu", 0)
    with pytest.raises(ValueError, match="nonnegative"):
        select_backend("wgpu", -1)
    with pytest.raises(ValueError, match="unknown"):
        select_backend("unknown")
    with pytest.raises(BackendUnavailable, match="unavailable"):
        select_backend("wgpu", 1000000)


def test_all_live_vulkan_dx12_adapters_and_strict_api():
    adapters = WgpuComputeDriver.list_adapters()
    exercised = []
    for item in adapters:
        backend = {"Vulkan": "vulkan", "D3D12": "dx12"}.get(item.backend_type)
        if backend is None:
            continue
        selected = select_backend(backend, item.index)
        left = np.linspace(-10, 10, 131, dtype=np.float32)
        right = np.linspace(3, -1, 131, dtype=np.float32)
        np.testing.assert_allclose(selected.vector_add(left, right), left + right, atol=1e-6)
        assert selected.info.api == item.backend_type
        assert selected.info.device == item.device
        wrong = "dx12" if backend == "vulkan" else "vulkan"
        with pytest.raises(BackendUnavailable, match="unavailable"):
            select_backend(wrong, item.index)
        exercised.append(f"{item.index}:{item.backend_type}:{item.device}")
    assert exercised, "acceptance requires real Vulkan/DX12 hardware, not skipped tests"
    print("live adapters: " + ", ".join(exercised))


def test_auto_and_indexed_wgpu_execute():
    auto = select_backend()
    np.testing.assert_array_equal(auto.vector_add([3, 7], [4, -1]), [7, 6])
    adapters = WgpuComputeDriver.list_adapters()
    assert adapters
    item = next(item for item in adapters if item.backend_type == "Vulkan")
    for backend in ("wgpu", "auto"):
        selected = select_backend(backend, item.index)
        assert selected.info.device == item.device
        np.testing.assert_array_equal(selected.vector_add([2], [5]), [7])


def test_cli_reports_real_compute_and_errors(capsys):
    assert main(["--backend", "cpu"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["selected"]["name"] == "cpu"
    assert data["vector_add"] == [4, 3, 8]
    assert main(["--backend", "wgpu", "--gpu-adapter", "1000000"]) == 1
    assert "unavailable" in capsys.readouterr().err


def test_public_atlas_subcommand_in_real_process():
    result = subprocess.run(
        [sys.executable, "-m", "atlas", "silicon", "--backend", "vulkan", "--gpu-adapter", "0"],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["selected"]["api"] == "Vulkan"
    assert data["vector_add"] == [4, 3, 8]


def run_acceptance() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_193_CLI_BACKENDS_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(run_acceptance())
