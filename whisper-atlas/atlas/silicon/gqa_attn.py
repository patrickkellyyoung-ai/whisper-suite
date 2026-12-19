"""NVRTC grouped-query decode attention, directly indexing strided KV caches.

No KV-repeat tensor or context-sized score buffer is allocated. Each query
head indexes its KV head by integer division and uses stable online softmax.
FP32 accumulation reuses the common storage and block-reduction headers.
"""
from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.pop(0)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from atlas.silicon.kernels.swiglu_cu import _HELPERS as STORAGE_CUH
from atlas.silicon.kernels.warp_ops import WARP_OPS_CUH
from atlas.silicon.nvrtc_driver import get_driver

_DTYPES = {torch.float32: (0, "f32"), torch.float16: (1, "f16"), torch.bfloat16: (2, "bf16")}
_BODY = r"""
template<int Type>
__device__ void grouped_decode(
    const void* q, const void* k, const void* v, void* out,
    int heads, int kv_heads, int context, int width, int first, float scale,
    long long qb, long long qh, long long qd,
    long long kb, long long kh, long long kt, long long kd,
    long long vb, long long vh, long long vt, long long vd) {
    const int batch = blockIdx.x / heads;
    const int head = blockIdx.x % heads;
    const int kv_head = head / (heads / kv_heads);
    const long long query = batch * qb + head * qh;
    const long long key = batch * kb + kv_head * kh;
    const long long value = batch * vb + kv_head * vh;
    float accum[8] = {0.0f};
    float maximum = __int_as_float(0xff800000);
    float denominator = 0.0f;
    for (int token = first; token < context; ++token) {
        float dot = 0.0f;
        for (int d = threadIdx.x; d < width; d += blockDim.x)
            dot += atlas_gated::load<Type>(q, query + d * qd)
                 * atlas_gated::load<Type>(k, key + token * kt + d * kd);
        const float score = atlas_silicon::block_sum(dot) * scale;
        const float next_max = fmaxf(maximum, score);
        const float previous_weight = expf(maximum - next_max);
        const float weight = expf(score - next_max);
        for (int slot = 0, d = threadIdx.x; d < width; ++slot, d += blockDim.x)
            accum[slot] = accum[slot] * previous_weight
                        + weight * atlas_gated::load<Type>(v, value + token * vt + d * vd);
        denominator = denominator * previous_weight + weight;
        maximum = next_max;
    }
    for (int slot = 0, d = threadIdx.x; d < width; ++slot, d += blockDim.x)
        atlas_gated::store<Type>(out, (unsigned long long)blockIdx.x * width + d,
                                accum[slot] / denominator);
}
"""
_SIGNATURE = """
const void* q, const void* k, const void* v, void* out,
int heads, int kv_heads, int context, int width, int first, float scale,
long long qb, long long qh, long long qd,
long long kb, long long kh, long long kt, long long kd,
long long vb, long long vh, long long vt, long long vd
"""
GQA_DECODE_CU = STORAGE_CUH + WARP_OPS_CUH + _BODY + "\n".join(
    f'extern "C" __global__ void atlas_gqa_{name}({_SIGNATURE}) {{'
    f'grouped_decode<{storage}>(q,k,v,out,heads,kv_heads,context,width,first,scale,'
    'qb,qh,qd,kb,kh,kt,kd,vb,vh,vt,vd);}'
    for storage, name in _DTYPES.values()
)


def gqa_decode(query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, *,
               scale: float | None = None, sliding_window: int | None = None) -> torch.Tensor:
    """Attend one latest-position query [B,Hq,D] over [B,Hkv,T,D] KV.

    Supports strided and offset CUDA FP32/FP16/BF16 tensors, including MQA
    (Hkv=1). Head width is 1..1024. All KV positions are already past/current;
    an optional positive window retains the last positions. Inference only,
    asynchronous on the caller's current PyTorch stream, with no CPU fallback.
    """
    tensors = (query, keys, values)
    if any(not isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise TypeError("query, keys and values must be torch.Tensor instances")
    if query.device.type != "cuda" or any(tensor.device != query.device for tensor in tensors):
        raise ValueError("query, keys and values must be on the same CUDA device")
    if query.dtype not in _DTYPES or any(tensor.dtype != query.dtype for tensor in tensors):
        raise ValueError("query, keys and values must share FP32/FP16/BF16 dtype")
    if query.ndim != 3 or keys.ndim != 4 or values.shape != keys.shape:
        raise ValueError("query must be [B,Hq,D]; keys and values must match [B,Hkv,T,D]")
    batch, heads, width = query.shape
    key_batch, kv_heads, context, key_width = keys.shape
    if (min(batch, heads, kv_heads, context) < 1 or width != key_width or key_batch != batch
            or not 1 <= width <= 1024 or heads % kv_heads):
        raise ValueError("nonempty shapes must match and Hq must be a multiple of Hkv; D must be 1..1024")
    if max(batch * heads, context, heads, kv_heads) > 2**31 - 1:
        raise ValueError("launch dimensions must not exceed INT_MAX")
    if any(tensor.requires_grad for tensor in tensors):
        raise ValueError("GQA kernel is inference-only; detach inputs explicitly")
    if sliding_window is not None and (type(sliding_window) is not int or sliding_window < 1):
        raise ValueError("sliding_window must be a positive integer")
    if scale is not None and (isinstance(scale, bool) or not isinstance(scale, (int, float))):
        raise ValueError("scale must be a finite float32 value")
    factor = ctypes.c_float(width ** -0.5 if scale is None else scale).value
    if not math.isfinite(factor):
        raise ValueError("scale must be a finite float32 value")
    first = 0 if sliding_window is None else max(0, context - sliding_window)
    with torch.cuda.device(query.device):
        output = torch.empty(query.shape, dtype=query.dtype, device=query.device)
        driver = get_driver()
        function = driver.get_function(GQA_DECODE_CU, f"atlas_gqa_{_DTYPES[query.dtype][1]}",
                                       device_idx=query.device.index)
        stream = torch.cuda.current_stream(query.device)
        strides = [ctypes.c_int64(stride) for tensor in tensors for stride in tensor.stride()]
        driver.launch(function, (batch * heads, 1, 1), (128, 1, 1),
                      [query, keys, values, output, heads, kv_heads, context, width, first, factor, *strides],
                      stream_ptr=stream.cuda_stream)
        for tensor in tensors:
            tensor.record_stream(stream)
        return output


def main() -> int:
    import pytest
    result = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "silicon" /
                             "test_silicon_066_gqa_attn.py"), "-q"])
    if result == 0:
        print("SILICON-066 PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
