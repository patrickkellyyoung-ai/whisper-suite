"""Fixed-storage, absolute-position KV ring for sliding-window inference layers."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


class SlidingWindowKV:
    """One layer's cache. Instantiate independently for each sliding layer.

    append accepts prefill chunks, retaining only their final window. attend
    computes the newest position only: decode one token at a time when earlier
    queries in a chunk also need outputs. get returns chronological views (or
    bounded concatenations at wrap); views may be overwritten by later appends.
    """

    def __init__(self, window_size: int, *, batch_size: int = 1,
                 num_kv_heads: int = 1, head_dim: int = 64,
                 device: str | torch.device = "cpu",
                 dtype: torch.dtype = torch.float32):
        for name, value in (("window_size", window_size), ("batch_size", batch_size),
                            ("num_kv_heads", num_kv_heads), ("head_dim", head_dim)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError("KV dtype must be floating point")
        self.window_size = window_size
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        shape = (batch_size, num_kv_heads, window_size, head_dim)
        self._keys = torch.empty(shape, device=device, dtype=dtype)
        self._values = torch.empty_like(self._keys)
        self.total_tokens = 0
        self.next_position = 0

    @property
    def nbytes(self) -> int:
        return sum(tensor.numel() * tensor.element_size()
                   for tensor in (self._keys, self._values))

    @property
    def length(self) -> int:
        return min(self.total_tokens, self.window_size)

    def reset(self, start_position: int = 0) -> None:
        if (isinstance(start_position, bool) or not isinstance(start_position, int)
                or start_position < 0):
            raise ValueError("start_position must be a nonnegative integer")
        self.total_tokens = 0
        self.next_position = start_position

    @torch.no_grad()
    def append(self, keys: torch.Tensor, values: torch.Tensor,
               *, start_position: int | None = None) -> None:
        if start_position is not None and (
            isinstance(start_position, bool) or not isinstance(start_position, int)
            or start_position != self.next_position
        ):
            raise ValueError(f"expected start_position {self.next_position}")
        for name, tensor in (("keys", keys), ("values", values)):
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 4:
                raise ValueError(f"{name} must be a [batch, heads, tokens, dim] tensor")
            if (tensor.shape[0], tensor.shape[1], tensor.shape[3]) != (
                self.batch_size, self.num_kv_heads, self.head_dim
            ) or tensor.shape[2] < 1:
                raise ValueError(f"{name} has incompatible cache geometry")
            if tensor.device != self._keys.device or tensor.dtype != self._keys.dtype:
                raise ValueError(f"{name} must match cache device and dtype")
        if keys.shape != values.shape:
            raise ValueError("keys and values must have identical shapes")
        count = keys.shape[2]
        retained = min(count, self.window_size)
        skip = count - retained
        slot = (self.next_position + skip) % self.window_size
        first = min(retained, self.window_size - slot)
        for source, target in ((keys, self._keys), (values, self._values)):
            source = source[:, :, skip:, :]
            target[:, :, slot:slot + first, :].copy_(source[:, :, :first, :])
            if first < retained:
                target[:, :, :retained - first, :].copy_(source[:, :, first:, :])
        self.total_tokens += count
        self.next_position += count

    def get(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        size = self.length
        oldest = (self.next_position - size) % self.window_size

        def chronological(tensor: torch.Tensor) -> torch.Tensor:
            if size == 0:
                return tensor[:, :, :0, :]
            first = min(size, self.window_size - oldest)
            if first == size:
                return tensor[:, :, oldest:oldest + size, :]
            return torch.cat((tensor[:, :, oldest:, :],
                              tensor[:, :, :size - first, :]), dim=2)

        positions = torch.arange(self.next_position - size, self.next_position,
                                 device=self._keys.device, dtype=torch.int64)
        return chronological(self._keys), chronological(self._values), positions

    def attend(self, query: torch.Tensor, *, scale: float | None = None) -> torch.Tensor:
        """GQA attention at the latest appended position, with no future keys."""
        if self.length == 0:
            raise RuntimeError("cannot attend an empty KV cache")
        if not isinstance(query, torch.Tensor) or query.ndim != 4:
            raise ValueError("query must be a [batch, heads, 1, dim] tensor")
        if (query.shape[0] != self.batch_size or query.shape[2:] != (1, self.head_dim)
                or query.shape[1] < 1 or query.shape[1] % self.num_kv_heads):
            raise ValueError("query geometry must match the cache and GQA head ratio")
        if query.device != self._keys.device or query.dtype != self._keys.dtype:
            raise ValueError("query must match cache device and dtype")
        if scale is not None and (not math.isfinite(scale) or scale <= 0):
            raise ValueError("scale must be positive and finite")
        keys, values, _ = self.get()
        ratio = query.shape[1] // self.num_kv_heads
        if ratio != 1:
            keys = keys.repeat_interleave(ratio, dim=1)
            values = values.repeat_interleave(ratio, dim=1)
        return F.scaled_dot_product_attention(query, keys, values, dropout_p=0,
                                             is_causal=False, scale=scale)


def main() -> int:
    generator = torch.Generator().manual_seed(410)
    window, tokens, heads, dim = 8, 16, 2, 16
    q = torch.randn(1, heads, tokens, dim, generator=generator)
    k = torch.randn(1, 1, tokens, dim, generator=generator)
    v = torch.randn(1, 1, tokens, dim, generator=generator)
    positions = torch.arange(tokens)
    mask = ((positions[None, :] <= positions[:, None]) &
            (positions[None, :] > positions[:, None] - window))
    expected = F.scaled_dot_product_attention(
        q, k.repeat_interleave(heads, dim=1), v.repeat_interleave(heads, dim=1),
        attn_mask=mask, dropout_p=0,
    )
    cache = SlidingWindowKV(window, num_kv_heads=1, head_dim=dim)
    outputs = []
    pointers = (cache._keys.data_ptr(), cache._values.data_ptr())
    for index in range(tokens):
        cache.append(k[:, :, index:index + 1], v[:, :, index:index + 1])
        outputs.append(cache.attend(q[:, :, index:index + 1]))
    actual = torch.cat(outputs, dim=2)
    if not torch.allclose(actual, expected, atol=1e-6, rtol=1e-6):
        raise AssertionError("ring attention differs from full masked attention")
    if pointers != (cache._keys.data_ptr(), cache._values.data_ptr()):
        raise AssertionError("KV storage was reallocated")
    print(f"tokens={tokens} window={window} stored={cache.length} "
          f"kv_bytes={cache.nbytes} max_abs={float((actual - expected).abs().max()):.3g}")
    print("ATLAS_410_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
