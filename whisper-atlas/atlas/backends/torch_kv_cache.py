"""ATLAS-131: GPU KV cache with per-session VRAM accounting.

Pre-allocates per-layer K/V tensor pairs on a CUDA device for fixed
``(n_layers, n_kv_heads, max_seq_len, head_dim)``, then serves decode steps
by writing each new K/V slice in place — no per-token allocation, no copies.

Byte accounting is exact: ``nbytes`` is computed from the pre-allocated
tensors' ``numel * element_size`` (and cross-checked against the requested
shape/dtype), per session and in total across the manager. ``free()``
explicitly releases a session's tensors; freed sessions report 0 bytes,
reject appends, and a second ``free()`` is a no-op. Overflow past
``max_seq_len`` raises instead of silently wrapping.
"""
from __future__ import annotations

from typing import Any

import torch


class SessionKVCache:
    """One session's pre-allocated per-layer K/V buffers on one device."""

    def __init__(self, *, n_layers: int, n_kv_heads: int, max_seq_len: int,
                 head_dim: int, device: str = "cuda:0", dtype: torch.dtype = torch.float32):
        if min(n_layers, n_kv_heads, max_seq_len, head_dim) <= 0:
            raise ValueError("n_layers/n_kv_heads/max_seq_len/head_dim must be positive")
        self.n_layers, self.n_kv_heads = n_layers, n_kv_heads
        self.max_seq_len, self.head_dim = max_seq_len, head_dim
        self.device = torch.device(device)
        self.dtype = dtype
        shape = (1, n_kv_heads, max_seq_len, head_dim)
        self._k = [torch.empty(shape, device=self.device, dtype=dtype) for _ in range(n_layers)]
        self._v = [torch.empty(shape, device=self.device, dtype=dtype) for _ in range(n_layers)]
        self.length = 0
        self.freed = False
        # Exact accounting from the allocations themselves.
        self._bytes = sum(t.numel() * t.element_size() for t in self._k + self._v)
        expected = n_layers * 2 * n_kv_heads * max_seq_len * head_dim * torch.tensor(
            [], dtype=dtype).element_size()
        assert self._bytes == expected, (self._bytes, expected)

    @property
    def nbytes(self) -> int:
        return 0 if self.freed else self._bytes

    def _check_live(self):
        if self.freed:
            raise RuntimeError("KV cache session has been freed")

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Write one position's K/V (shapes ``(1, n_kv_heads, 1, head_dim)``)."""
        self._check_live()
        if not (0 <= layer < self.n_layers):
            raise IndexError(f"layer {layer} out of range [0,{self.n_layers})")
        if self.length >= self.max_seq_len:
            raise OverflowError(f"KV cache full ({self.max_seq_len} positions)")
        for name, incoming, buf in (("k", k, self._k[layer]), ("v", v, self._v[layer])):
            if tuple(incoming.shape) != (1, self.n_kv_heads, 1, self.head_dim):
                raise ValueError(f"{name} shape {tuple(incoming.shape)} != "
                                 f"(1,{self.n_kv_heads},1,{self.head_dim})")
            buf[:, :, self.length:self.length + 1, :] = incoming.to(
                device=buf.device, dtype=buf.dtype)
        if layer == self.n_layers - 1:
            self.length += 1

    def append_all(self, ks: list[torch.Tensor], vs: list[torch.Tensor]) -> None:
        """Append one position across all layers; length advances exactly once."""
        self._check_live()
        if len(ks) != self.n_layers or len(vs) != self.n_layers:
            raise ValueError(f"expected {self.n_layers} layer tensors, got {len(ks)}/{len(vs)}")
        for layer in range(self.n_layers):
            self.append(layer, ks[layer], vs[layer])

    def get(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Live K/V views for a layer up to the current length."""
        self._check_live()
        if not (0 <= layer < self.n_layers):
            raise IndexError(f"layer {layer} out of range [0,{self.n_layers})")
        return (self._k[layer][:, :, : self.length, :],
                self._v[layer][:, :, : self.length, :])

    def free(self) -> None:
        """Explicitly release GPU buffers. Idempotent; frees report 0 bytes."""
        if self.freed:
            return
        self._k = []
        self._v = []
        self.freed = True
        self.length = 0
        torch.cuda.empty_cache()

    def __enter__(self) -> "SessionKVCache":
        return self

    def __exit__(self, *exc) -> None:
        self.free()


class GpuKVCacheManager:
    """Owns named sessions sharing one cache geometry; exact aggregate bytes."""

    def __init__(self, *, n_layers: int, n_kv_heads: int, max_seq_len: int,
                 head_dim: int, device: str = "cuda:0", dtype: torch.dtype = torch.float32):
        self._geom = dict(n_layers=n_layers, n_kv_heads=n_kv_heads,
                          max_seq_len=max_seq_len, head_dim=head_dim,
                          device=device, dtype=dtype)
        self._sessions: dict[str, SessionKVCache] = {}

    def create_session(self, session_id: str) -> SessionKVCache:
        if session_id in self._sessions and not self._sessions[session_id].freed:
            raise ValueError(f"session {session_id!r} already exists")
        cache = SessionKVCache(**self._geom)
        self._sessions[session_id] = cache
        return cache

    def get_session(self, session_id: str) -> SessionKVCache:
        return self._sessions[session_id]

    def free_session(self, session_id: str) -> None:
        cache = self._sessions.pop(session_id, None)
        if cache is not None:
            cache.free()

    def session_bytes(self, session_id: str) -> int:
        cache = self._sessions.get(session_id)
        return cache.nbytes if cache is not None else 0

    def total_bytes(self) -> int:
        return sum(c.nbytes for c in self._sessions.values())

    def sessions(self) -> list[str]:
        return sorted(self._sessions)

    def free_all(self) -> None:
        for cache in self._sessions.values():
            cache.free()
        self._sessions.clear()

    def device_info(self) -> dict[str, Any]:
        return {"geom": {k: str(v) for k, v in self._geom.items()},
                "sessions": self.sessions(),
                "total_bytes": self.total_bytes(),
                "per_session_bytes": {s: self.session_bytes(s) for s in self.sessions()}}
