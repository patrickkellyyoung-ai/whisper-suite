"""Double-buffered async layer streaming executor for oversized models (ATLAS3-062-R2).

When a model's layers do not all fit in VRAM, each layer is loaded into one of
``slots`` persistent device buffers while the previous/current layer is being
computed.  This module implements the scheduling half of that pipeline with
real threads and deterministic hooks:

  * Layer ``i`` is loaded on a background DMA thread into slot A.
  * Before layer ``i`` is computed, layer ``i+1`` is submitted for loading into
    the other free slot (prefetch distance 1), so loading the next layer
    overlaps compute of the current one on the main (GPU) thread.
  * A slot is never reused until compute on its layer finished; peak resident
    slots never exceed the configured count.
  * Loader or compute failures cancel pending prefetches and propagate cleanly.

The loader callback receives ``(layer, slot)`` and returns a bytes-like payload
(``<= slot_capacity_bytes``); the executor stores it in the persistent
``LayerSlot`` buffer.  The compute callback receives ``(layer, payload)`` on the
calling thread.  ``LayerStreamer.run`` returns ``StreamResults(results, stats)``.

Run tests:  python -I atlas\\native\\runtime\\test_layer_streamer.py
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple

TOKEN = "ATLAS3-062-R2_OK"


class LayerStreamError(RuntimeError):
    """Raised for invalid streaming configuration or loader payloads."""


@dataclass
class LayerSlot:
    """Persistent device-buffer surrogate reused across layers."""

    index: int
    capacity: int
    layer: Any = None
    payload: Optional[bytes] = None
    generation: int = 0

    def is_resident(self) -> bool:
        return self.layer is not None


@dataclass(frozen=True)
class StreamStats:
    layers: int
    loads: int
    prefetches: int
    waits: int
    slot_switches: int
    peak_resident: int
    overlap_count: int


@dataclass
class StreamResults:
    results: List[Any] = field(default_factory=list)
    stats: Optional[StreamStats] = None


Loader = Callable[[Any, LayerSlot], Any]
Compute = Callable[[Any, bytes], Any]


class LayerStreamer:
    """Double-buffered async layer loader/compute pipeline."""

    def __init__(self, *, slot_capacity_bytes: int, slots: int = 2,
                 loader: Optional[Loader] = None,
                 name: str = "layer-streamer") -> None:
        if not isinstance(slot_capacity_bytes, int) or isinstance(slot_capacity_bytes, bool) \
                or slot_capacity_bytes < 1:
            raise LayerStreamError("slot_capacity_bytes must be a positive integer")
        if not isinstance(slots, int) or isinstance(slots, bool) or slots < 2:
            raise LayerStreamError("double buffering requires slots >= 2")
        self.slot_capacity_bytes = slot_capacity_bytes
        self.slots: List[LayerSlot] = [
            LayerSlot(index=i, capacity=slot_capacity_bytes) for i in range(slots)
        ]
        self._loader = loader
        self._executor = ThreadPoolExecutor(max_workers=1,
                                            thread_name_prefix=f"{name}-loader")
        self._closed = False
        self._lock = threading.Lock()
        self._timings: List[Tuple[str, int, float]] = []
        self._stats: Optional[StreamStats] = None

    # -- introspection --------------------------------------------------------
    @property
    def stats(self) -> Optional[StreamStats]:
        return self._stats

    @property
    def resident(self) -> List[LayerSlot]:
        return [s for s in self.slots if s.is_resident()]

    def _record(self, event: str, index: int) -> None:
        with self._lock:
            self._timings.append((event, index, time.perf_counter()))

    def _load_into(self, layer: Any, slot: LayerSlot, loader: Loader, pos: int) -> bytes:
        self._record("load_start", pos)
        payload = loader(layer, slot)
        if payload is None:
            raise LayerStreamError(f"loader returned None for layer {layer!r}")
        if isinstance(payload, str):
            raise LayerStreamError("loader payload must be bytes-like, not str")
        try:
            data = bytes(payload)
        except TypeError as exc:
            raise LayerStreamError("loader payload must be bytes-like") from exc
        if len(data) > slot.capacity:
            raise LayerStreamError(
                f"layer {layer!r} payload is {len(data)} bytes, slot capacity is {slot.capacity}")
        self._record("load_end", pos)
        return data

    def run(self, layers: Sequence[Any], compute: Optional[Compute] = None,
            *, loader: Optional[Loader] = None) -> StreamResults:
        """Stream ``layers`` in order, prefetching one layer ahead."""
        if self._closed:
            raise LayerStreamError("streamer is closed")
        fn_loader = loader or self._loader
        if fn_loader is None:
            raise LayerStreamError("no loader configured")
        if compute is None:
            raise LayerStreamError("compute callback is required")
        items = list(layers)
        if not items:
            stats = StreamStats(0, 0, 0, 0, 0, 0, 0)
            self._stats = stats
            return StreamResults([], stats)

        free: List[int] = [s.index for s in self.slots]
        pending: dict[int, Tuple[Future, int]] = {}   # position -> (future, slot_index)
        results: List[Any] = []
        loads = prefetches = waits = switches = 0
        peak_resident = 0
        last_slot = None
        self._timings = []
        self._lock = threading.Lock()
        error: Optional[BaseException] = None

        def submit(pos: int) -> None:
            nonlocal prefetches
            if pos >= len(items) or pos in pending:
                return
            if not free:
                raise LayerStreamError("no free slot available for prefetch")
            slot_index = free.pop(0)
            slot = self.slots[slot_index]
            # Slot must be empty before a new load writes into it.
            slot.layer = None
            slot.payload = None
            slot.generation += 1
            self._record("prefetch_submit", pos)
            fut = self._executor.submit(self._load_into, items[pos], slot, fn_loader, pos)
            pending[pos] = (fut, slot_index)
            prefetches += 1

        try:
            submit(0)
            for pos, layer in enumerate(items):
                fut, slot_index = pending.pop(pos)
                slot = self.slots[slot_index]
                if not fut.done():
                    waits += 1
                data = fut.result()
                slot.layer = layer
                slot.payload = data
                loads += 1
                if last_slot is not None and last_slot != slot_index:
                    switches += 1
                last_slot = slot_index
                # Prefetch the next layer while this one is about to compute.
                submit(pos + 1)
                resident_now = sum(1 for s in self.slots if s.is_resident())
                peak_resident = max(peak_resident, resident_now + len(pending))
                self._record("compute_start", pos)
                try:
                    result = compute(layer, data)
                finally:
                    self._record("compute_end", pos)
                results.append(result)
                # Release the current slot only after compute finished.
                slot.layer = None
                slot.payload = None
                free.append(slot_index)
        except BaseException as exc:  # noqa: BLE001 - we re-raise after cleanup
            error = exc
            for fut, slot_index in pending.values():
                fut.cancel()
            for fut, slot_index in pending.values():
                if not fut.cancelled():
                    try:
                        fut.result(timeout=5)
                    except BaseException:
                        pass
                slot = self.slots[slot_index]
                slot.layer = None
                slot.payload = None
            for slot in self.slots:
                slot.layer = None
                slot.payload = None
            pending.clear()
        finally:
            if error is not None and not self._closed:
                # Leave executor usable after a failed call before re-raising.
                pass

        if error is not None:
            raise error

        def _ts(event: str, pos: int) -> Optional[float]:
            for ev, idx, t in self._timings:
                if ev == event and idx == pos:
                    return t
            return None

        overlaps = 0
        for pos in range(len(items) - 1):
            c_start, c_end = _ts("compute_start", pos), _ts("compute_end", pos)
            l_start, l_end = _ts("load_start", pos + 1), _ts("load_end", pos + 1)
            if None in (c_start, c_end, l_start, l_end):
                continue
            # Intervals [l_start, l_end] and [c_start, c_end] genuinely overlap.
            if l_start < c_end and l_end > c_start:
                overlaps += 1
        stats = StreamStats(len(items), loads, prefetches, waits, switches,
                            peak_resident, overlaps)
        self._stats = stats
        return StreamResults(results, stats)

    # Convenience: just the result list.
    def stream(self, layers: Sequence[Any], compute: Optional[Compute] = None,
               *, loader: Optional[Loader] = None) -> List[Any]:
        return self.run(layers, compute, loader=loader).results

    def close(self) -> None:
        if self._closed:
            return
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._closed = True
        for slot in self.slots:
            slot.layer = None
            slot.payload = None

    def __enter__(self) -> "LayerStreamer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def main() -> int:
    layers = ["L0", "L1", "L2", "L3"]
    with LayerStreamer(slot_capacity_bytes=16, slots=2,
                       loader=lambda layer, slot: layer.encode() * 4) as s:
        res = s.run(layers, lambda layer, payload: f"{layer}:{payload[:4]!r}")
        assert res.results[0].startswith("'L0'") or "L0" in res.results[0]
        assert len(res.results) == 4
        assert res.stats.loads == 4 and res.stats.prefetches == 4
        assert res.stats.peak_resident <= 2
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
