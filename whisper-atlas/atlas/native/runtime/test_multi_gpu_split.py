"""Tests for the multi-GPU split coordinator (ATLAS3-072)."""

import os
import sys

import pytest

WHISPER_ATLAS = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas"
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, WHISPER_ATLAS):
    if p not in sys.path:
        sys.path.insert(0, p)

import multi_gpu_split as mg  # noqa: E402

torch = pytest.importorskip("torch")

GB = 1024 ** 3


def dev(name, vram_gb, idx=0, kind="cuda"):
    return mg.Device(name=name, kind=kind, index=idx, vram_bytes=int(vram_gb * GB))


needs_two = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="needs at least two CUDA devices")


# ---- device model ----------------------------------------------------------

def test_usable_bytes_applies_reserve():
    d = dev("a", 10)
    assert d.usable_bytes == int(10 * GB * 0.9)


def test_zero_reserve_uses_full_memory():
    d = mg.Device("a", "cuda", 0, 8 * GB, reserve_fraction=0.0)
    assert d.usable_bytes == 8 * GB


# ---- pipeline planning -------------------------------------------------------

def test_pipeline_equal_devices_split_evenly():
    plan = mg.plan_pipeline(32, [dev("a", 8, 0), dev("b", 8, 1)])
    assert [r.count for r in plan] == [16, 16]


def test_pipeline_proportional_to_vram():
    plan = mg.plan_pipeline(30, [dev("big", 16, 0), dev("small", 8, 1)])
    counts = [r.count for r in plan]
    assert sum(counts) == 30
    assert counts[0] > counts[1]
    assert counts[0] == pytest.approx(20, abs=1)


def test_pipeline_ranges_are_contiguous_and_cover_all_layers():
    plan = mg.plan_pipeline(40, [dev("a", 12, 0), dev("b", 6, 1), dev("c", 4, 2)])
    assert plan[0].start == 0
    for prev, nxt in zip(plan, plan[1:]):
        assert prev.stop == nxt.start
    assert plan[-1].stop == 40


def test_pipeline_every_device_gets_a_layer_when_possible():
    plan = mg.plan_pipeline(3, [dev("huge", 80, 0), dev("tiny", 1, 1), dev("mid", 8, 2)])
    assert all(r.count >= 1 for r in plan)
    assert sum(r.count for r in plan) == 3


def test_pipeline_single_device_takes_everything():
    plan = mg.plan_pipeline(24, [dev("only", 8)])
    assert plan[0].start == 0 and plan[0].stop == 24


def test_pipeline_rejects_zero_layers():
    with pytest.raises(mg.SplitError):
        mg.plan_pipeline(0, [dev("a", 8)])


def test_pipeline_rejects_no_devices():
    with pytest.raises(mg.SplitError, match="at least one"):
        mg.plan_pipeline(4, [])


def test_pipeline_rejects_duplicate_devices():
    with pytest.raises(mg.SplitError, match="distinct"):
        mg.plan_pipeline(4, [dev("a", 8, 0), dev("a", 8, 0)])


def test_pipeline_rejects_zero_memory_devices():
    with pytest.raises(mg.SplitError, match="usable memory"):
        mg.plan_pipeline(4, [dev("a", 0, 0), dev("b", 0, 1)])


def test_pipeline_mixed_cuda_and_vulkan_planned():
    plan = mg.plan_pipeline(12, [dev("rtx", 8, 0), dev("intel", 4, 0, kind="vulkan")])
    assert {r.device.kind for r in plan} == {"cuda", "vulkan"}
    assert sum(r.count for r in plan) == 12


def test_describe_reports_layers_per_device():
    plan = mg.plan_pipeline(4, [dev("a", 8, 0), dev("b", 8, 1)])
    info = mg.describe(plan)
    assert info[0] == {"device": "a", "layers": [0, 2], "count": 2}


# ---- tensor planning ---------------------------------------------------------

def test_tensor_plan_is_block_aligned():
    plan = mg.plan_tensor(256, [dev("a", 8, 0), dev("b", 4, 1)])
    for p in plan:
        assert (p.stop - p.start) % mg.BLOCK_WIDTH == 0
    assert plan[-1].stop == 256


def test_tensor_plan_proportional_split():
    plan = mg.plan_tensor(320, [dev("a", 8, 0), dev("b", 8, 1)])
    assert plan[0].stop - plan[0].start == 160


def test_tensor_plan_rejects_unaligned_width():
    with pytest.raises(mg.SplitError, match="multiple of 32"):
        mg.plan_tensor(100, [dev("a", 8)])


def test_tensor_plan_rejects_more_devices_than_blocks():
    with pytest.raises(mg.SplitError, match="more devices"):
        mg.plan_tensor(32, [dev("a", 8, 0), dev("b", 8, 1)])


def test_tensor_plan_gives_each_device_a_block():
    plan = mg.plan_tensor(96, [dev("huge", 80, 0), dev("tiny", 1, 1), dev("mid", 8, 2)])
    assert all(p.stop - p.start >= mg.BLOCK_WIDTH for p in plan)
    assert plan[-1].stop == 96


def test_tensor_plan_rejects_no_devices():
    with pytest.raises(mg.SplitError):
        mg.plan_tensor(64, [])


# ---- discovery ----------------------------------------------------------------

def test_discover_matches_torch_device_count():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    devices = mg.discover_cuda_devices()
    assert len(devices) == torch.cuda.device_count()
    assert all(d.kind == "cuda" and d.vram_bytes > 0 for d in devices)


# ---- real multi-GPU numerics --------------------------------------------------

@needs_two
def test_tensor_split_matmul_matches_single_device():
    devices = mg.discover_cuda_devices()[:2]
    g = torch.Generator().manual_seed(0)
    x = torch.randn(8, 96, generator=g)
    w = torch.randn(96, 256, generator=g)
    plan = mg.plan_tensor(256, devices)
    split = mg.tensor_matmul(x, w, plan).cpu()
    ref = x @ w
    assert torch.allclose(split, ref, atol=1e-4, rtol=1e-4)


@needs_two
def test_tensor_split_uses_both_devices():
    devices = mg.discover_cuda_devices()[:2]
    plan = mg.plan_tensor(512, devices)
    assert {p.device.index for p in plan} == {0, 1}


@needs_two
def test_tensor_split_output_lives_on_first_device():
    devices = mg.discover_cuda_devices()[:2]
    x = torch.randn(4, 32)
    w = torch.randn(32, 128)
    out = mg.tensor_matmul(x.cuda(0), w, mg.plan_tensor(128, devices))
    assert out.device.index == 0


@needs_two
def test_tensor_matmul_rejects_plan_not_covering_columns():
    devices = mg.discover_cuda_devices()[:2]
    x = torch.randn(2, 32)
    w = torch.randn(32, 128)
    bad = [mg.ColumnRange(devices[0], 0, 32)]
    with pytest.raises(mg.SplitError, match="cover"):
        mg.tensor_matmul(x, w, bad)


def test_tensor_matmul_rejects_vulkan_plan():
    x = torch.randn(2, 32)
    w = torch.randn(32, 32)
    plan = [mg.ColumnRange(dev("intel", 4, 0, kind="vulkan"), 0, 32)]
    with pytest.raises(mg.SplitError, match="CUDA"):
        mg.tensor_matmul(x, w, plan)


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-072-R2 PASS")
    raise SystemExit(code)
