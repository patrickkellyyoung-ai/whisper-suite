"""ATLAS-354: pinned-memory DMA streaming of packed tensors to ``cuda:N``.

Moves raw (quantized, already-packed) tensor bytes from a **read-only mmap**
of a model shard to GPU memory through a *ring of pinned host staging slots*
and a dedicated CUDA copy stream per device:

    mmap (ACCESS_READ) --memcpy--> pinned slot[i] --H2D (async)--> device buffer
                                      ^ slot[i+1] is refilled while slot[i] is in flight

* No disk copies and no temporary files: the only host copy is the memcpy into
  a reusable pinned slot; the mapping is never written.
* A slot is reused only after the CUDA event recorded for its previous H2D copy
  has completed, so a transfer in flight can never be overwritten.
* Each device owns its own ring, copy stream and lock; ``stream_many`` runs one
  worker thread per device so ``cuda:0`` and ``cuda:1`` fill concurrently.
* ``submit`` enqueues every chunk and returns a ``TransferHandle`` immediately
  after the last chunk is *queued*; ``handle.result()`` waits for the data and
  returns a flat ``uint8`` CUDA tensor of exactly ``nbytes``.
* Resources are accounted: ``stats()`` reports pinned bytes and live handles and
  ``close()`` releases every pinned slot (idempotent; use-after-close raises).

Everything is validated up front (device exists, span inside the file, sizes
positive) so a bad request never allocates device memory.
"""
from __future__ import annotations

import hashlib
import mmap
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import torch

DEFAULT_SLOT_BYTES = 4 * 1024 * 1024
DEFAULT_SLOTS = 4


class PinnedDmaError(RuntimeError):
    pass


@dataclass(frozen=True)
class TensorSpan:
    """A byte range of one file: where a packed tensor lives."""

    name: str
    path: str
    offset: int
    nbytes: int


def spans_from_source(source: Any) -> list[TensorSpan]:
    """One span per tensor of an ATLAS ``TensorSource`` (offsets honour ``data_start``)."""
    base = int(getattr(source, "data_start", 0) or 0)
    return [TensorSpan(t.name, str(t.shard_path), base + int(t.offset), int(t.nbytes))
            for t in source.list_tensors()]


def _device_index(device: Any) -> int:
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"pinned DMA needs a CUDA device, got {device!r}")
    idx = 0 if dev.index is None else dev.index
    if not torch.cuda.is_available() or idx >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {device!r} is not available "
                         f"({torch.cuda.device_count() if torch.cuda.is_available() else 0} device(s))")
    return idx


class _Ring:
    """Pinned staging slots + copy stream for one device."""

    def __init__(self, index: int, slot_bytes: int, n_slots: int):
        self.index = index
        self.device = torch.device("cuda", index)
        self.slot_bytes = slot_bytes
        self.slots: list[torch.Tensor] = []
        self.views: list[np.ndarray] = []
        self.events: list[Optional[torch.cuda.Event]] = [None] * n_slots
        self.lock = threading.Lock()
        self.next_slot = 0
        with torch.cuda.device(index):
            self.stream = torch.cuda.Stream(device=self.device)
            for _ in range(n_slots):
                t = torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=True)
                self.slots.append(t)
                self.views.append(t.numpy())  # writable numpy alias of the pinned slot
        self.wait_count = 0  # times a slot's previous copy had to be awaited
        self.chunks = 0
        self.bytes = 0

    @property
    def pinned_bytes(self) -> int:
        return self.slot_bytes * len(self.slots)

    def release(self) -> None:
        with self.lock:
            for ev in self.events:
                if ev is not None:
                    ev.synchronize()
            self.stream.synchronize()
            self.views.clear()
            self.slots.clear()
            self.events = []


class TransferHandle:
    """An enqueued transfer. ``result()`` waits and returns the device tensor."""

    def __init__(self, span: TensorSpan, ring: _Ring, dev_buf: torch.Tensor,
                 done_event: Optional[torch.cuda.Event], digest: Optional[str], owner: "PinnedDmaStreamer"):
        self.span = span
        self.device = ring.device
        self._ring = ring
        self._buf = dev_buf
        self._event = done_event
        self.source_sha256 = digest  # sha256 of the bytes read from the mmap (if requested)
        self._owner = owner
        self._finished = False

    def done(self) -> bool:
        return self._finished or self._event is None or self._event.query()

    def result(self) -> torch.Tensor:
        if not self._finished:
            if self._event is not None:
                self._event.synchronize()
            self._finished = True
            self._owner._retire(self)
        return self._buf


class PinnedDmaStreamer:
    def __init__(self, devices: Sequence[Any] = ("cuda:0",), *, slot_bytes: int = DEFAULT_SLOT_BYTES,
                 n_slots: int = DEFAULT_SLOTS):
        if slot_bytes < 1:
            raise ValueError("slot_bytes must be >= 1")
        if n_slots < 2:
            raise ValueError("n_slots must be >= 2 so staging can overlap the copy")
        indices = sorted({_device_index(d) for d in devices})
        if not indices:
            raise ValueError("at least one device is required")
        self.slot_bytes, self.n_slots = int(slot_bytes), int(n_slots)
        self._rings: dict[int, _Ring] = {}
        self._maps: dict[str, tuple[Any, mmap.mmap]] = {}
        self._map_lock = threading.Lock()
        self._live = 0
        self._live_lock = threading.Lock()
        self._closed = False
        try:
            for i in indices:
                self._rings[i] = _Ring(i, self.slot_bytes, self.n_slots)
        except BaseException:
            self.close()
            raise

    # -- helpers ---------------------------------------------------------------------
    def _check_open(self) -> None:
        if self._closed:
            raise PinnedDmaError("streamer is closed")

    def _mmap_for(self, path: str) -> mmap.mmap:
        key = str(Path(path))
        with self._map_lock:
            if key not in self._maps:
                fh = open(key, "rb")
                try:
                    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
                except BaseException:
                    fh.close()
                    raise
                self._maps[key] = (fh, mm)
            return self._maps[key][1]

    def _validate(self, span: TensorSpan) -> mmap.mmap:
        if span.nbytes < 0 or span.offset < 0:
            raise ValueError(f"{span.name}: offset/nbytes must be non-negative")
        if not os.path.isfile(span.path):
            raise FileNotFoundError(span.path)
        size = os.path.getsize(span.path)
        if span.offset + span.nbytes > size:
            raise ValueError(f"{span.name}: range [{span.offset}, {span.offset + span.nbytes}) "
                             f"is past the end of {span.path} ({size} bytes)")
        return self._mmap_for(span.path)

    def _retire(self, _handle: TransferHandle) -> None:
        with self._live_lock:
            self._live -= 1

    # -- transfer --------------------------------------------------------------------------
    def submit(self, span: TensorSpan, device: Any = None, *, hash_source: bool = False) -> TransferHandle:
        """Stage ``span`` through the pinned ring to ``device``; returns once all copies are queued."""
        self._check_open()
        idx = next(iter(self._rings)) if device is None else _device_index(device)
        if idx not in self._rings:
            raise ValueError(f"device cuda:{idx} was not enabled for this streamer")
        ring = self._rings[idx]
        mm = self._validate(span)
        src = np.frombuffer(mm, dtype=np.uint8, count=span.nbytes, offset=span.offset) if span.nbytes else None
        sha = hashlib.sha256() if hash_source else None
        with ring.lock:
            self._check_open()
            with torch.cuda.device(idx):
                dev_buf = torch.empty(span.nbytes, dtype=torch.uint8, device=ring.device)
                # The copies run on ring.stream: keep the allocator from recycling this
                # block until they finish, even if the caller drops the handle early.
                dev_buf.record_stream(ring.stream)
            last_event = None
            pos = 0
            while pos < span.nbytes:
                n = min(ring.slot_bytes, span.nbytes - pos)
                s = ring.next_slot
                ring.next_slot = (s + 1) % len(ring.slots)
                prev = ring.events[s]
                if prev is not None:
                    if not prev.query():
                        ring.wait_count += 1
                    prev.synchronize()  # the slot's last H2D must finish before we overwrite it
                chunk = src[pos:pos + n]
                ring.views[s][:n] = chunk
                if sha is not None:
                    sha.update(chunk)
                with torch.cuda.stream(ring.stream):
                    dev_buf[pos:pos + n].copy_(ring.slots[s][:n], non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(ring.stream)
                ring.events[s] = ev
                last_event = ev
                ring.chunks += 1
                ring.bytes += n
                pos += n
            del src
        with self._live_lock:
            self._live += 1
        return TransferHandle(span, ring, dev_buf, last_event, sha.hexdigest() if sha else None, self)

    def stream(self, span: TensorSpan, device: Any = None, *, hash_source: bool = False) -> torch.Tensor:
        """Blocking convenience: submit then wait."""
        return self.submit(span, device, hash_source=hash_source).result()

    def stream_many(self, spans: Iterable[TensorSpan], devices: Optional[Sequence[Any]] = None,
                    *, hash_source: bool = False) -> dict[str, torch.Tensor]:
        """Round-robin ``spans`` across devices; one worker thread per device. Returns name -> tensor."""
        self._check_open()
        spans = list(spans)
        idxs = sorted(self._rings) if devices is None else [_device_index(d) for d in devices]
        for i in idxs:
            if i not in self._rings:
                raise ValueError(f"device cuda:{i} was not enabled for this streamer")
        names = [s.name for s in spans]
        if len(set(names)) != len(names):
            raise ValueError("span names must be unique")
        for s in spans:  # fail before any device memory is touched
            self._validate(s)
        buckets: dict[int, list[TensorSpan]] = {i: [] for i in idxs}
        for n, s in enumerate(spans):
            buckets[idxs[n % len(idxs)]].append(s)
        out: dict[str, torch.Tensor] = {}

        def work(i: int) -> list[tuple[str, torch.Tensor]]:
            handles = [self.submit(s, i, hash_source=hash_source) for s in buckets[i]]
            return [(h.span.name, h.result()) for h in handles]

        with ThreadPoolExecutor(max_workers=len(idxs)) as ex:
            for res in ex.map(work, idxs):
                out.update(res)
        return out

    # -- accounting / lifecycle -----------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        return {
            "closed": self._closed,
            "devices": [f"cuda:{i}" for i in sorted(self._rings)],
            "pinned_bytes": sum(r.pinned_bytes for r in self._rings.values()),
            "live_handles": self._live,
            "open_maps": len(self._maps),
            "chunks": sum(r.chunks for r in self._rings.values()),
            "bytes_streamed": sum(r.bytes for r in self._rings.values()),
            "slot_waits": sum(r.wait_count for r in self._rings.values()),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for r in self._rings.values():
            r.release()
        with self._map_lock:
            for fh, mm in self._maps.values():
                try:
                    mm.close()
                finally:
                    fh.close()
            self._maps.clear()

    def __enter__(self) -> "PinnedDmaStreamer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def main(argv: Optional[list] = None) -> int:
    import argparse  # noqa: PLC0415
    ap = argparse.ArgumentParser(description="Stream a file range to the GPU through the pinned ring and verify it")
    ap.add_argument("path")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--nbytes", type=int, default=-1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--slot-bytes", type=int, default=DEFAULT_SLOT_BYTES)
    args = ap.parse_args(argv)
    size = os.path.getsize(args.path)
    nbytes = size - args.offset if args.nbytes < 0 else args.nbytes
    with PinnedDmaStreamer([args.device], slot_bytes=args.slot_bytes) as st:
        t = st.stream(TensorSpan("cli", args.path, args.offset, nbytes), args.device, hash_source=True)
        got = hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()
        with open(args.path, "rb") as fh:
            fh.seek(args.offset)
            want = hashlib.sha256(fh.read(nbytes)).hexdigest()
        print(f"{nbytes} bytes -> {t.device}: {'OK' if got == want else 'MISMATCH'}  stats={st.stats()}")
        return 0 if got == want else 1


if __name__ == "__main__":
    raise SystemExit(main())
