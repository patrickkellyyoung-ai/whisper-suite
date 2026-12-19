"""SILICON-155: measured NVIDIA/Intel workgroups and native subgroup execution."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.universal_router import _VECTOR_ADD_WGSL
from atlas.silicon.wgpu.adapters import open_adapter
from atlas.silicon.wgpu.workgroup_tuner import TuningError, tune_workgroups
from atlas.silicon.wgpu_driver import get_wgpu_driver

PLAIN = _VECTOR_ADD_WGSL.replace("@workgroup_size(64)", "@workgroup_size($WORKGROUP_SIZE)")
SUBGROUP = """
@group(0) @binding(0) var<storage, read> lhs: array<f32>;
@group(0) @binding(1) var<storage, read> rhs: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@compute @workgroup_size($WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(subgroup_invocation_id) lane: u32) {
    let value = lhs[gid.x] + rhs[gid.x];
    let shuffled = subgroupShuffle(value, lane);
    if (gid.x < arrayLength(&lhs)) { out[gid.x] = shuffled; }
}
"""


@pytest.fixture
def buffers():
    allocated = []

    def create(driver):
        left = np.linspace(-2, 8, 512, dtype=np.float32)
        right = np.linspace(3, -5, 512, dtype=np.float32)
        binding = [driver.create_storage_buffer(left), driver.create_storage_buffer(right),
                   driver.create_empty_storage_buffer(left.nbytes)]
        allocated.extend(binding)
        return binding, left + right

    yield create
    for buffer in allocated:
        buffer.destroy()


@pytest.mark.parametrize("vendor", ["NVIDIA", "Intel"])
def test_measured_workgroups_and_feature_rejection(vendor, buffers):
    driver = open_adapter("vulkan", vendor=vendor)
    binding, expected = buffers(driver)
    report = tune_workgroups(driver, {"plain": PLAIN, "subgroup": SUBGROUP}, binding, 512, expected,
                             candidates=[32, 64, 128, 1000000], repeats=3)
    assert len(report.trials) == 3
    assert report.best.median_ms == min(trial.median_ms for trial in report.trials)
    assert all(len(trial.milliseconds) == 3 for trial in report.trials)
    assert all(value > 0 for trial in report.trials for value in trial.milliseconds)
    assert any("feature not enabled" in reason for reason in report.rejected)
    assert any("exceeds" in reason for reason in report.rejected)
    print("live measured tuning:", driver.info, report)


def test_native_subgroup_candidates_actually_execute(buffers):
    base = open_adapter("vulkan", vendor="NVIDIA")
    assert "subgroup" in base.adapter.features
    driver = get_wgpu_driver(adapter_index=base.info.index, required_features=["subgroup"])
    binding, expected = buffers(driver)
    report = tune_workgroups(driver, {"subgroup": SUBGROUP}, binding, 512, expected, repeats=2)
    assert len(report.trials) == 4, report.rejected
    assert report.best.variant == "subgroup"
    assert not report.rejected
    print("live subgroup tuning:", report)


def test_wrong_arithmetic_is_not_selected_as_fastest(buffers):
    driver = open_adapter()
    binding, expected = buffers(driver)
    wrong = PLAIN.replace("lhs[index] + rhs[index]", "lhs[index] - rhs[index]")
    with pytest.raises(TuningError, match="incorrect output"):
        tune_workgroups(driver, {"plain": wrong}, binding, 512, expected, repeats=1)


def test_all_rejected_candidates_and_invalid_requests(buffers):
    driver = open_adapter()
    binding, expected = buffers(driver)
    with pytest.raises(TuningError, match="no usable"):
        tune_workgroups(driver, {"plain": PLAIN}, binding, 512, expected, candidates=[1000000])
    for kwargs in ({"repeats": 0}, {"warmups": -1}, {"candidates": []},
                   {"candidates": [1, True]}, {"atol": float("nan")}):
        with pytest.raises(ValueError):
            tune_workgroups(driver, {"plain": PLAIN}, binding, 512, expected, **kwargs)
    with pytest.raises(ValueError, match="placeholder"):
        tune_workgroups(driver, {"plain": "fn main() {}"}, binding, 512, expected)
