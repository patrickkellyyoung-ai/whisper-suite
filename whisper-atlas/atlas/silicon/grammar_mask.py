"""Grammar mask kernel: allowed-token mask via a real NVRTC CUDA kernel.

``GrammarMasker.apply_mask(input_ids, allowed_ids)`` returns a float
mask (1.0 where the input token is in the allowed set, else 0.0).
On CUDA the mask is computed by launching ``KERNEL_SOURCE`` through
the atlas NVRTC driver bridge (same launch path as the day-0
kernels); on CPU a torch reference implementation is used.  Both
paths are exercised by the SILICON-139 authenticity audit.
"""
from __future__ import annotations

import ctypes

import torch

from atlas.silicon.nvrtc_driver import get_driver

KERNEL_SOURCE = """
extern "C" __global__ void grammar_mask_kernel(
    const int* __restrict__ input_ids,
    const int* __restrict__ allowed_ids,
    int num_allowed,
    float* __restrict__ output_mask,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    bool allowed = false;
    int token_id = input_ids[idx];
    for (int i = 0; i < num_allowed; ++i) {
        if (token_id == allowed_ids[i]) { allowed = true; break; }
    }
    output_mask[idx] = allowed ? 1.0f : 0.0f;
}
"""


class GrammarMasker:
    """Allowed-token masker backed by a real NVRTC kernel on CUDA."""

    def __init__(self, device: str | None = None):
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self._driver = get_driver() if self.device.startswith("cuda") else None
        self._fn = None

    def apply_mask(self, input_ids: torch.Tensor,
                   allowed_ids: torch.Tensor) -> torch.Tensor:
        """Return float mask: 1.0 where input token is allowed, else 0.0."""
        if self.device.startswith("cuda") and input_ids.is_cuda:
            return self._apply_cuda(input_ids, allowed_ids)
        return self._apply_cpu(input_ids, allowed_ids)

    def _apply_cpu(self, input_ids, allowed_ids):
        allowed = set(int(v) for v in allowed_ids.reshape(-1).tolist())
        mask = torch.zeros(input_ids.shape, dtype=torch.float32,
                           device=input_ids.device)
        for i, v in enumerate(input_ids.reshape(-1).tolist()):
            if int(v) in allowed:
                mask.reshape(-1)[i] = 1.0
        return mask

    def _apply_cuda(self, input_ids, allowed_ids):
        dev_idx = input_ids.device.index or 0
        inp = input_ids.reshape(-1).to(torch.int32).contiguous()
        allow = allowed_ids.reshape(-1).to(torch.int32).contiguous()
        out = torch.empty(inp.shape, dtype=torch.float32, device=inp.device)
        if self._fn is None:
            self._fn = self._driver.get_function(
                KERNEL_SOURCE, "grammar_mask_kernel", device_idx=dev_idx)
        block = 256
        grid = -(-inp.numel() // block)
        self._driver.launch(
            self._fn, grid=(grid, 1, 1), block=(block, 1, 1),
            args=[inp, allow, ctypes.c_int32(int(allow.numel())), out,
                  ctypes.c_int32(int(inp.numel()))],
            stream_ptr=torch.cuda.current_stream(dev_idx).cuda_stream)
        torch.cuda.synchronize(dev_idx)
        return out.reshape(input_ids.shape)


def test_grammar_mask_logic():
    masker = GrammarMasker()
    input_ids = torch.tensor([10, 20, 30, 40, 50], dtype=torch.int32)
    allowed_ids = torch.tensor([20, 40], dtype=torch.int32)
    expected = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    result = masker.apply_mask(input_ids, allowed_ids)
    assert torch.allclose(result.float().cpu(), expected)

    result_empty = masker.apply_mask(input_ids, torch.tensor([1, 2, 3], dtype=torch.int32))
    assert torch.sum(result_empty) == 0

    result_all = masker.apply_mask(
        input_ids, torch.tensor([10, 20, 30, 40, 50, 60], dtype=torch.int32))
    assert torch.all(result_all == 1.0)


def run_tests():
    test_grammar_mask_logic()
    print("GRAMMAR_MASK_OK")


if __name__ == "__main__":
    run_tests()
