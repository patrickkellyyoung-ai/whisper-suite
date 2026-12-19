"""Compile and execute original shuffle reductions on live CUDA devices."""
import pytest
import torch

from atlas.silicon.kernels.warp_ops import WARP_OPS_CUH, reduce_rows
from atlas.silicon.nvrtc_driver import get_driver


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
def test_rows_partial_warps_arbitrary_blocks_and_current_stream(device):
    assert torch.cuda.is_available()
    generator = torch.Generator(device=f"cuda:{device}").manual_seed(710)
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        for columns in (1, 7, 31, 32, 33, 257, 4099):
            values = torch.randn((7, columns), generator=generator, device=f"cuda:{device}")
            # A negative-only row exposes incorrect zero initialization for max.
            values[0] = -values[0].abs() - 1
            for block in (1, 3, 17, 31, 32, 33, 63, 96, 255, 256, 511, 1024):
                sums = reduce_rows(values, block_size=block)
                maxima = reduce_rows(values, operation="max", block_size=block)
                torch.testing.assert_close(sums.double(), values.double().sum(1), atol=8e-5, rtol=2e-5)
                torch.testing.assert_close(maxima, values.max(1).values, atol=0, rtol=0)
    torch.cuda.synchronize(device)
    print(f"REAL_GPU_ROWS_OK device={device} shapes=7 block_sizes=12 sum_and_max")


_REUSE_CU = WARP_OPS_CUH + r"""
extern "C" __global__ void reuse(float* out) {
    float sum = atlas_silicon::block_sum(float(threadIdx.x + 1));
    float sum2 = atlas_silicon::block_sum(float(threadIdx.x + 2));
    float maximum = atlas_silicon::block_max(-float(threadIdx.x + 1));
    out[threadIdx.x * 3] = sum;
    out[threadIdx.x * 3 + 1] = sum2;
    out[threadIdx.x * 3 + 2] = maximum;
}
extern "C" __global__ void warp_only(float* out) {
    unsigned mask = __activemask();
    float a = atlas_silicon::warp_sum(float(threadIdx.x + 1), mask);
    float b = atlas_silicon::warp_max(-float(threadIdx.x + 1), mask);
    if ((threadIdx.x & 31) == 0) {
        out[(threadIdx.x / 32) * 2] = a;
        out[(threadIdx.x / 32) * 2 + 1] = b;
    }
}
"""


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
def test_header_composition_broadcast_reuse_and_warp_prefix(device):
    driver = get_driver()
    with torch.cuda.device(device):
        for block in (1, 3, 17, 31, 32, 33, 47, 65, 1023, 1024):
            out = torch.empty((block, 3), device=f"cuda:{device}")
            fn = driver.get_function(_REUSE_CU, "reuse", device_idx=device)
            driver.launch(fn, (1, 1, 1), (block, 1, 1), [out],
                          stream_ptr=torch.cuda.current_stream(device).cuda_stream)
            expected = torch.tensor([block * (block + 1) / 2, block * (block + 3) / 2, -1.],
                                    device=out.device).expand_as(out)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            warps = (block + 31) // 32
            out = torch.empty((warps, 2), device=out.device)
            fn = driver.get_function(_REUSE_CU, "warp_only", device_idx=device)
            driver.launch(fn, (1, 1, 1), (block, 1, 1), [out],
                          stream_ptr=torch.cuda.current_stream(device).cuda_stream)
            expected = [[sum(range(start + 1, min(start + 32, block) + 1)), -(start + 1)]
                        for start in range(0, block, 32)]
            torch.testing.assert_close(out.cpu(), torch.tensor(expected, dtype=torch.float32), rtol=0, atol=0)


def test_nan_infinity_empty_and_input_validation():
    assert torch.cuda.device_count() > 0, "live CUDA hardware required"
    values = torch.tensor([[float("nan"), -3., -2.], [float("nan")] * 3,
                           [float("-inf"), 4., float("inf")]], device="cuda")
    maximum = reduce_rows(values, operation="max")
    torch.testing.assert_close(maximum.cpu(), torch.tensor([-2., float("-inf"), float("inf")]))
    sums = reduce_rows(values)
    assert torch.isnan(sums[:2]).all() and torch.isnan(sums[2])
    assert reduce_rows(torch.empty((0, 3), device="cuda")).shape == (0,)
    for block in (0, 1025, True, 2.5):
        with pytest.raises(ValueError, match="block_size"):
            reduce_rows(values, block_size=block)
    with pytest.raises(ValueError, match="operation"):
        reduce_rows(values, operation="median")
    with pytest.raises(ValueError, match="CUDA float32"):
        reduce_rows(values.cpu())
    with pytest.raises(ValueError, match="CUDA float32"):
        reduce_rows(values.double())
    with pytest.raises(ValueError, match="contiguous"):
        reduce_rows(values.t())
    with pytest.raises(ValueError, match="columns"):
        reduce_rows(torch.empty((3, 0), device="cuda"))
