"""Persistent GPU activation scratchpad with zero per-token allocation (ATLAS3-055-R2).

The arena preallocates one persistent storage buffer per named activation slot
(x, residual, normed input, q/k/v, attention output, MLP gate/up/down, logits)
when it is constructed.  Per token the forward pass only calls ``write`` /
``binding`` / ``read``; no wgpu buffer is ever created again.

Why per-slot buffers instead of one contiguous buffer: WebGPU forbids using the
same buffer as STORAGE_READ_ONLY and STORAGE_READ_WRITE in the same compute
dispatch, and a transformer step always reads one activation while writing
another.  Separate persistent buffers per slot keep bind groups legal while
still paying zero allocations per token.  The ``ArenaPlan`` still reports a
256-byte-aligned packed manifest so memory budgets can be computed.

API summary::

    plan = build_transformer_plan(max_tokens=1, hidden_size=4096,
                                  intermediate_size=11008,
                                  n_heads=32, head_dim=128, vocab=32000)
    arena = ActivationArena(device, plan)
    arena.write("x", np.zeros(4096, dtype=np.float32))
    entry = arena.binding("x")            # {"buffer": ..., "offset": 0, "size": ...}
    arena.read("q", shape=(32, 128))      # float32 copy back on CPU

All buffers are allocated once at construction (``stats.allocations`` is
constant until ``close``), slots can hold float32 or int32 data via raw bytes,
and ``binding``/``entries`` never allocate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

TOKEN = "ATLAS3-055-R2_OK"

ALIGNMENT = 256
FLOAT32_BYTES = 4


class ArenaError(ValueError):
    """Raised for invalid plans, unknown slots or mismatched data sizes."""


@dataclass(frozen=True)
class Slot:
    name: str
    offset: int
    n_floats: int
    nbytes: int

    def to_dict(self) -> dict:
        return {"name": self.name, "offset": self.offset,
                "n_floats": self.n_floats, "nbytes": self.nbytes}


class ArenaPlan:
    """Computes aligned slot offsets for one persistent buffer."""

    def __init__(self) -> None:
        self._slots: Dict[str, Slot] = {}
        self._cursor = 0
        self._frozen = False

    def reserve(self, name: str, n_floats: int) -> Slot:
        if self._frozen:
            raise ArenaError("plan is frozen; cannot reserve new slots")
        if not isinstance(name, str) or not name.strip():
            raise ArenaError("slot name must be a non-empty string")
        if not isinstance(n_floats, int) or isinstance(n_floats, bool) or n_floats < 1:
            raise ArenaError(f"n_floats must be a positive integer, got {n_floats!r}")
        if name in self._slots:
            raise ArenaError(f"duplicate slot name: {name!r}")
        if self._cursor % ALIGNMENT:
            self._cursor += ALIGNMENT - (self._cursor % ALIGNMENT)
        nbytes = n_floats * FLOAT32_BYTES
        slot = Slot(name, self._cursor, n_floats, nbytes)
        self._slots[name] = slot
        self._cursor += nbytes
        return slot

    def freeze(self) -> "ArenaPlan":
        self._frozen = True
        return self

    def slot(self, name: str) -> Slot:
        try:
            return self._slots[name]
        except KeyError:
            raise ArenaError(f"unknown slot: {name!r}") from None

    def has(self, name: str) -> bool:
        return name in self._slots

    @property
    def slots(self) -> List[Slot]:
        return list(self._slots.values())

    @property
    def total_bytes(self) -> int:
        """Total buffer size with the final 256-byte alignment padding."""
        if self._cursor == 0:
            return 0
        return ((self._cursor + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT

    @property
    def used_bytes(self) -> int:
        return self._cursor

    def names(self) -> List[str]:
        return list(self._slots)

    def manifest(self) -> Dict[str, dict]:
        return {name: slot.to_dict() for name, slot in self._slots.items()}


def build_transformer_plan(
    *,
    max_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    n_heads: int,
    head_dim: int,
    n_kv_heads: Optional[int] = None,
    vocab: int = 0,
    logits_tokens: int = 1,
) -> ArenaPlan:
    """Create the standard per-layer scratch layout for a transformer step."""
    def _pos(name: str, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ArenaError(f"{name} must be a positive integer, got {value!r}")
        return value

    max_tokens = _pos("max_tokens", max_tokens)
    hidden_size = _pos("hidden_size", hidden_size)
    intermediate_size = _pos("intermediate_size", intermediate_size)
    n_heads = _pos("n_heads", n_heads)
    head_dim = _pos("head_dim", head_dim)
    n_kv_heads = _pos("n_kv_heads", n_kv_heads) if n_kv_heads is not None else n_heads
    if n_kv_heads > n_heads:
        raise ArenaError("n_kv_heads cannot exceed n_heads")
    if vocab < 0:
        raise ArenaError("vocab must be >= 0")
    if vocab:
        _pos("logits_tokens", logits_tokens)

    plan = ArenaPlan()
    tokens_hidden = max_tokens * hidden_size
    attn_width = max_tokens * n_heads * head_dim
    kv_width = max_tokens * n_kv_heads * head_dim
    mlp_width = max_tokens * intermediate_size

    plan.reserve("x", tokens_hidden)
    plan.reserve("residual", tokens_hidden)
    plan.reserve("norm", tokens_hidden)
    plan.reserve("q", attn_width)
    plan.reserve("k", kv_width)
    plan.reserve("v", kv_width)
    plan.reserve("attn_out", attn_width)
    plan.reserve("gate", mlp_width)
    plan.reserve("up", mlp_width)
    plan.reserve("down", tokens_hidden)
    if vocab:
        plan.reserve("logits", logits_tokens * vocab)
    return plan.freeze()


@dataclass(frozen=True)
class ArenaStats:
    allocations: int
    buffer_bytes: int
    writes: int
    reads: int
    token_steps: int
    closed: bool


class ActivationArena:
    """Persistent per-slot GPU scratchpad backed by a wgpu device."""

    def __init__(self, device: Any, plan: ArenaPlan, *, label: str = "activation-arena",
                 usage: Optional[int] = None) -> None:
        if not isinstance(plan, ArenaPlan):
            raise ArenaError("plan must be an ArenaPlan")
        if plan.total_bytes < 1:
            raise ArenaError("plan has no slots; reserve at least one before allocating")
        self._device = device
        self._plan = plan.freeze()
        self._label = label
        try:
            import wgpu  # type: ignore
        except ImportError as exc:
            raise ArenaError("the wgpu package is required") from exc
        self._wgpu = wgpu
        if usage is None:
            usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
        self._usage = usage
        self._spec: Dict[str, Slot] = {s.name: s for s in plan.slots}
        self._buffers: Dict[str, Any] = {}
        try:
            for name, slot in self._spec.items():
                self._buffers[name] = device.create_buffer(
                    size=slot.nbytes, usage=usage, label=f"{label}:{name}")
        except Exception:
            for buf in self._buffers.values():
                try:
                    buf.destroy()
                except Exception:
                    pass
            raise
        self._allocs = len(self._buffers)
        self._writes = 0
        self._reads = 0
        self._token_steps = 0
        self._closed = False

    # -- properties -----------------------------------------------------------
    def buffer_for(self, name: str) -> Any:
        """Return the persistent buffer backing a slot."""
        self._open()
        self._slot(name)
        return self._buffers[name]

    @property
    def buffers(self) -> Dict[str, Any]:
        return dict(self._buffers)

    @property
    def device(self) -> Any:
        return self._device

    @property
    def plan(self) -> ArenaPlan:
        return self._plan

    @property
    def buffer_bytes(self) -> int:
        return self._plan.total_bytes

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def stats(self) -> ArenaStats:
        return ArenaStats(self._allocs, self._plan.total_bytes, self._writes,
                          self._reads, self._token_steps, self._closed)

    def _open(self) -> None:
        if self._closed:
            raise ArenaError("arena is closed")

    def _slot(self, name: str) -> Slot:
        try:
            return self._spec[name]
        except KeyError:
            raise ArenaError(f"unknown slot: {name!r}") from None

    # -- zero-allocation per-token operations ---------------------------------
    def begin_token(self) -> int:
        """Mark the start of one decode/prefill token step (no allocation)."""
        self._open()
        self._token_steps += 1
        return self._token_steps

    def write(self, name: str, values: np.ndarray) -> None:
        """Upload an array into a slot via queue.write_buffer (no new buffer)."""
        self._open()
        slot = self._slot(name)
        arr = np.ascontiguousarray(values)
        if arr.dtype.hasobject:
            raise ArenaError("cannot upload object arrays to the GPU arena")
        if arr.nbytes != slot.nbytes:
            raise ArenaError(
                f"slot {name!r} expects {slot.nbytes} bytes, got {arr.nbytes}")
        self._device.queue.write_buffer(self._buffers[name], 0, arr.tobytes())
        self._writes += 1

    def write_raw(self, name: str, data: bytes | bytearray | memoryview) -> None:
        self._open()
        slot = self._slot(name)
        raw = bytes(data)
        if len(raw) != slot.nbytes:
            raise ArenaError(
                f"slot {name!r} expects {slot.nbytes} bytes, got {len(raw)}")
        self._device.queue.write_buffer(self._buffers[name], 0, raw)
        self._writes += 1

    def read(self, name: str, shape: Optional[Tuple[int, ...]] = None,
             dtype: Any = np.float32) -> np.ndarray:
        """Download a slot back to a freshly owned CPU array (no GPU malloc)."""
        self._open()
        slot = self._slot(name)
        dt = np.dtype(dtype)
        if dt.hasobject:
            raise ArenaError("unsupported readback dtype")
        expected = slot.nbytes // dt.itemsize
        if slot.nbytes % dt.itemsize:
            raise ArenaError(f"dtype {dt} does not divide slot {name!r} bytes")
        if shape is None:
            shape = (expected,)
        if int(np.prod(shape)) != expected:
            raise ArenaError(
                f"shape {shape} needs {int(np.prod(shape))} elements, slot has {expected}")
        raw = self._device.queue.read_buffer(self._buffers[name], 0, slot.nbytes)
        self._reads += 1
        return np.frombuffer(raw, dtype=dt).reshape(shape).copy()

    def binding(self, name: str) -> Dict[str, Any]:
        """Bind-group resource dict for this slot (no allocation)."""
        self._open()
        slot = self._slot(name)
        return {"buffer": self._buffers[name], "offset": 0, "size": slot.nbytes}

    def entries(self, names: Sequence[str], first_binding: int = 0) -> List[Dict[str, Any]]:
        """Ready-made bind group entries for the named slots in order."""
        self._open()
        return [{"binding": first_binding + i, "resource": self.binding(name)}
                for i, name in enumerate(names)]

    def clear(self, name: str) -> None:
        """Zero one slot using queue.write_buffer (no allocation)."""
        self.write_raw(name, bytes(self._slot(name).nbytes))

    def snapshot_manifest(self) -> Dict[str, dict]:
        return self._plan.manifest()

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._device.queue.on_submitted_work_done_sync()
        except Exception:
            pass
        for buf in self._buffers.values():
            buf.destroy()
        self._buffers.clear()
        self._closed = True

    def __enter__(self) -> "ActivationArena":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def main() -> int:
    plan = build_transformer_plan(
        max_tokens=2, hidden_size=16, intermediate_size=32,
        n_heads=2, head_dim=8, n_kv_heads=1, vocab=64)
    assert plan.has("x") and plan.has("k") and plan.has("logits")
    assert all(s.offset % ALIGNMENT == 0 for s in plan.slots)
    for name in ("x", "q", "attn_out", "gate", "down"):
        assert plan.slot(name).nbytes > 0
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
