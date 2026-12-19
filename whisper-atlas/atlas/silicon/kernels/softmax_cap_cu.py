"""Native float32 causal softmax with Gemma cap, KV offsets and sliding windows."""
from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from atlas.silicon.kernels.warp_ops import WARP_OPS_CUH
from atlas.silicon.nvrtc_driver import get_driver


SOFTMAX_CU = WARP_OPS_CUH + r"""
__device__ float atlas_score(const float* scores, const unsigned char* mask,
                            unsigned long long base, int col, long long position,
                            int window, float scale, float cap) {
    const float neginf = __int_as_float(0xff800000);
    if (col > position || (window > 0 && col <= position - window) ||
        (mask && !mask[base + col])) return neginf;
    float v = scores[base + col];
    // An explicit -infinity remains a hard exclusion even when capping logits.
    if (v == neginf) return v;
    v *= scale;
    return cap > 0.0f ? cap * tanhf(v / cap) : v;
}
__device__ float atlas_probability(float v, float maximum) {
    const float neginf = __int_as_float(0xff800000);
    const float posinf = __int_as_float(0x7f800000);
    if (v == neginf) return 0.0f;
    if (isnan(v)) return v;
    if (maximum == posinf) return v == posinf ? 1.0f : 0.0f;
    return expf(v - maximum);
}
extern "C" __global__ void atlas_causal_softmax(
    const float* scores, const unsigned char* mask, float* out,
    int queries, int keys, int offset, int window, float scale, float cap) {
    const unsigned long long base = (unsigned long long)blockIdx.x * keys;
    const long long position = (long long)(blockIdx.x % queries) + offset;
    float maximum = atlas_silicon::identity<true>();
    for (unsigned long long col = threadIdx.x; col < (unsigned)keys; col += blockDim.x)
        maximum = fmaxf(maximum, atlas_score(scores, mask, base, col, position, window, scale, cap));
    maximum = atlas_silicon::block_max(maximum);
    float total = 0.0f;
    for (unsigned long long col = threadIdx.x; col < (unsigned)keys; col += blockDim.x)
        total += atlas_probability(atlas_score(scores, mask, base, col, position, window, scale, cap), maximum);
    total = atlas_silicon::block_sum(total);
    for (unsigned long long col = threadIdx.x; col < (unsigned)keys; col += blockDim.x) {
        float p = atlas_probability(atlas_score(scores, mask, base, col, position, window, scale, cap), maximum);
        out[base + col] = p == 0.0f ? 0.0f : p / total;
    }
}
"""


def _positive_float32(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be positive finite float32")
    try:
        converted = ctypes.c_float(value).value
    except OverflowError as error:
        raise ValueError(f"{name} must be positive finite float32") from error
    if not math.isfinite(converted) or converted <= 0:
        raise ValueError(f"{name} must be positive finite float32")
    return converted


def causal_softmax(scores: torch.Tensor, *, scale: float = 1.0, softcap: float | None = None,
                   query_offset: int | None = None, window: int | None = None,
                   mask: torch.Tensor | None = None, block_size: int = 256) -> torch.Tensor:
    """Reduce contiguous CUDA float32 ``[..., queries, keys]`` attention scores.

    Compute softmax(cap*tanh(scores*scale/cap)) over allowed keys. ``mask=True``
    permits a key; it must broadcast to scores on the same GPU. Causal query
    positions start at ``keys-queries`` by default (cached decode alignment).
    ``window`` includes the current token. Explicit -inf stays excluded after
    capping, and fully excluded rows return zero. Uncapped +inf ties share mass.
    NaN in an allowed logit propagates; masked logits never affect the result.
    The operation is asynchronous on the current stream; no CPU fallback exists.
    """
    if (not isinstance(scores, torch.Tensor) or scores.device.type != "cuda"
            or scores.dtype != torch.float32):
        raise ValueError("scores must be a CUDA float32 tensor")
    if scores.ndim < 2 or not scores.is_contiguous():
        raise ValueError("scores must be contiguous with at least two dimensions")
    queries, keys = scores.shape[-2:]
    if min(queries, keys) < 1 or max(queries, keys) > 2**31 - 1:
        raise ValueError("query/key dimensions must be in 1..INT_MAX")
    rows = scores.numel() // keys
    if rows > 2**31 - 1:
        raise ValueError("too many attention rows")
    offset = keys - queries if query_offset is None else query_offset
    if isinstance(offset, bool) or not isinstance(offset, int) or not 0 <= offset <= 2**31 - 1:
        raise ValueError("query_offset must be in 0..INT_MAX; provide it when queries exceed keys")
    if window is not None and (isinstance(window, bool) or not isinstance(window, int)
                               or not 1 <= window <= 2**31 - 1):
        raise ValueError("window must be in 1..INT_MAX")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or not 1 <= block_size <= 1024:
        raise ValueError("block_size must be in 1..1024")
    scale = _positive_float32(scale, "scale")
    cap = 0.0 if softcap is None else _positive_float32(softcap, "softcap")
    if mask is not None:
        if not isinstance(mask, torch.Tensor) or mask.device != scores.device or mask.dtype != torch.bool:
            raise ValueError("mask must be a bool tensor on the scores device")
        if torch.broadcast_shapes(mask.shape, scores.shape) != scores.shape:
            raise ValueError("mask cannot expand the scores shape")
    with torch.cuda.device(scores.device):
        expanded_mask = None if mask is None else mask.expand(scores.shape).contiguous()
        output = torch.empty_like(scores)
        if rows == 0:
            return output
        driver = get_driver()
        function = driver.get_function(SOFTMAX_CU, "atlas_causal_softmax", device_idx=scores.device.index)
        stream = torch.cuda.current_stream(scores.device)
        driver.launch(function, (rows, 1, 1), (block_size, 1, 1),
                      [scores, expanded_mask if expanded_mask is not None else ctypes.c_uint64(0),
                       output, ctypes.c_int32(queries), ctypes.c_int32(keys), ctypes.c_int32(offset),
                       ctypes.c_int32(window or 0), ctypes.c_float(scale), ctypes.c_float(cap)],
                      stream_ptr=stream.cuda_stream)
        scores.record_stream(stream)
        if expanded_mask is not None:
            expanded_mask.record_stream(stream)
        return output


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[3] / "tests" / "silicon" / "test_silicon_061_softmax_cap.py"
    result = pytest.main([str(tests), "-q", "-s"])
    if result == 0:
        print("SILICON_061_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
