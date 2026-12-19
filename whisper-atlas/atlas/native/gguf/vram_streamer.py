"""GGUF tensor streamer with a bounded, reused staging buffer.

Pillar 1 of Whisper ATLAS v3.0 Zero-Wrapper: native GGUF loading, no llama.cpp.

The streamer reads each tensor's bytes from disk in chunks no larger than
`chunk_bytes`, copying every chunk through ONE reused staging buffer, then hands
the chunk to a sink. Peak staging memory is therefore fixed at `chunk_bytes`
regardless of model size.

Sinks implement `write(name, dst_offset, chunk)` and `finish(name)`. This module
ships `HostSink`, which reassembles tensors in host memory and is what the
self-test verifies byte-for-byte against the file.

`CudaSink` uploads each chunk through a pinned host staging tensor into a CUDA
device buffer (torch). The self-test round-trips every tensor back from the GPU
and compares it to the source bytes. A Vulkan sink is not included.

Run directly for the self-test; a passing run prints VRAM_STREAMER_PASS.
"""
from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Protocol

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tensor_index as ti  # noqa: E402  (sibling module, path added above)


class Sink(Protocol):
    def write(self, name: str, dst_offset: int, chunk: memoryview) -> None: ...
    def finish(self, name: str) -> None: ...


class HostSink:
    """Reassembles each tensor into a host bytearray. Copies every chunk."""

    def __init__(self) -> None:
        self.buffers: Dict[str, bytearray] = {}
        self.finished: Dict[str, bool] = {}

    def write(self, name: str, dst_offset: int, chunk: memoryview) -> None:
        buf = self.buffers.setdefault(name, bytearray())
        if dst_offset != len(buf):
            raise ValueError(f"{name}: out-of-order write at {dst_offset}, expected {len(buf)}")
        buf.extend(chunk)

    def finish(self, name: str) -> None:
        self.finished[name] = True


class CudaSink:
    """Uploads each tensor into a CUDA device buffer through one pinned staging tensor.

    Each chunk is copied from the bounded host staging memoryview into the pinned
    buffer, then copied host-to-device into the tensor's offset in its device buffer.
    Requires torch with CUDA. Construction raises RuntimeError if CUDA is unavailable.
    """

    def __init__(self, device: str = "cuda:0", pinned_bytes: int = 1 << 20,
                 sizes: Optional[Dict[str, int]] = None) -> None:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        self._torch = torch
        self.device = torch.device(device)
        self.pinned = torch.empty(pinned_bytes, dtype=torch.uint8, pin_memory=True)
        self.sizes = dict(sizes or {})
        self.device_buffers: Dict[str, "torch.Tensor"] = {}
        self.written: Dict[str, int] = {}
        self.finished: Dict[str, bool] = {}

    def _device_buffer(self, name: str, need: int):
        buf = self.device_buffers.get(name)
        if buf is None:
            size = self.sizes.get(name, need)
            buf = self._torch.empty(size, dtype=self._torch.uint8, device=self.device)
            self.device_buffers[name] = buf
        return buf

    def write(self, name: str, dst_offset: int, chunk: memoryview) -> None:
        n = len(chunk)
        buf = self._device_buffer(name, dst_offset + n)
        if dst_offset + n > buf.numel():
            raise ValueError(f"{name}: write past device buffer ({dst_offset + n} > {buf.numel()})")
        if n > self.pinned.numel():
            raise ValueError(f"chunk {n} exceeds pinned staging {self.pinned.numel()}")
        host = self._torch.frombuffer(chunk, dtype=self._torch.uint8)
        self.pinned[:n].copy_(host)
        buf[dst_offset:dst_offset + n].copy_(self.pinned[:n], non_blocking=False)
        self.written[name] = dst_offset + n

    def finish(self, name: str) -> None:
        self._torch.cuda.synchronize(self.device)
        self.finished[name] = True

    def to_bytes(self, name: str) -> bytes:
        return bytes(self.device_buffers[name].cpu().numpy().tobytes())


@dataclass(frozen=True)
class StreamStats:
    tensors: int
    bytes_streamed: int
    chunks: int
    staging_bytes: int  # size of the single reused staging buffer


def stream_tensors(path: str, sink: Sink, chunk_bytes: int = 1 << 20,
                   names: Optional[Iterable[str]] = None) -> StreamStats:
    """Stream the named tensors (default: all) from `path` into `sink`.

    Refuses to stream a file whose index fails verification.
    """
    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    index = ti.build_index(path)
    issues = ti.verify(index)
    if issues:
        raise ValueError("refusing to stream invalid GGUF: " + "; ".join(issues[:3]))

    wanted = list(names) if names is not None else index.names()
    entries = [index.get(n) for n in wanted]  # KeyError for unknown names

    staging = bytearray(min(chunk_bytes, max((e.nbytes for e in entries), default=1) or 1))
    staging_view = memoryview(staging)
    total = chunks = 0
    with open(path, "rb") as fh:
        for entry in entries:
            fh.seek(entry.abs_offset)
            done = 0
            while done < entry.nbytes:
                want = min(len(staging), entry.nbytes - done)
                got = fh.readinto(staging_view[:want])
                if got != want:
                    raise IOError(f"{entry.name}: short read at {entry.abs_offset + done}")
                sink.write(entry.name, done, staging_view[:got])
                done += got
                total += got
                chunks += 1
            sink.finish(entry.name)
    return StreamStats(tensors=len(entries), bytes_streamed=total, chunks=chunks,
                       staging_bytes=len(staging))


# ---- Synthetic data for the self-test --------------------------------------

def _write_fixture(path: str, payloads: Dict[str, bytes]) -> None:
    """Writes a GGUF whose tensors carry the given raw bytes (F32/F16/I8 types used)."""
    import struct
    head = bytearray(b"GGUF" + struct.pack("<I", 3))
    head += struct.pack("<Q", len(payloads)) + struct.pack("<Q", 1)
    arch_key = b"general.architecture"
    head += struct.pack("<Q", len(arch_key)) + arch_key + struct.pack("<I", 8)
    head += struct.pack("<Q", 5) + b"llama"

    data = bytearray()
    rel = 0
    for name, payload in payloads.items():
        # I8 tensor: one byte per element, so n_elements == len(payload).
        raw = name.encode()
        head += struct.pack("<Q", len(raw)) + raw
        head += struct.pack("<I", 1) + struct.pack("<Q", len(payload))
        head += struct.pack("<I", 24) + struct.pack("<Q", rel)
        pad = (-len(payload)) % ti.DEFAULT_ALIGNMENT
        data += payload + b"\x00" * pad
        rel += len(payload) + pad
    pad = (-len(head)) % ti.DEFAULT_ALIGNMENT
    with open(path, "wb") as fh:
        fh.write(bytes(head) + b"\x00" * pad + bytes(data))


def _self_test() -> List[str]:
    import random
    failures: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    rng = random.Random(7)
    payloads = {
        "blk.0.attn_q.weight": bytes(rng.getrandbits(8) for _ in range(1000)),
        "blk.0.ffn_up.weight": bytes(rng.getrandbits(8) for _ in range(64)),
        "output.weight": bytes(rng.getrandbits(8) for _ in range(4096 + 7)),
    }
    tmp = tempfile.mkdtemp(prefix="vram_streamer_")
    path = os.path.join(tmp, "fixture.gguf")
    _write_fixture(path, payloads)

    # 1. Chunk smaller than every tensor, non-divisible sizes: reassembly is byte-exact.
    sink = HostSink()
    stats = stream_tensors(path, sink, chunk_bytes=300)
    for name, payload in payloads.items():
        check(bytes(sink.buffers.get(name, b"")) == payload,
              f"{name}: reassembled bytes differ from source")
        check(sink.finished.get(name) is True, f"{name}: finish() not called")
    check(stats.bytes_streamed == sum(len(p) for p in payloads.values()), "byte total wrong")
    check(stats.staging_bytes == 300, f"staging {stats.staging_bytes} != chunk 300")
    check(stats.tensors == 3, "tensor count wrong")
    # ceil(1000/300)=4, ceil(64/300)=1, ceil(4103/300)=14 -> 19 chunks
    check(stats.chunks == 4 + 1 + 14, f"chunk count {stats.chunks}")

    # 2. One chunk covers everything; staging is capped to the largest tensor.
    sink2 = HostSink()
    stats2 = stream_tensors(path, sink2, chunk_bytes=1 << 30)
    check(stats2.staging_bytes == 4103, f"staging not capped: {stats2.staging_bytes}")
    check(stats2.chunks == 3, f"expected one chunk per tensor, got {stats2.chunks}")
    check(bytes(sink2.buffers["output.weight"]) == payloads["output.weight"], "big-chunk mismatch")

    # 3. Subset streaming only touches named tensors.
    sink3 = HostSink()
    stream_tensors(path, sink3, chunk_bytes=128, names=["blk.0.ffn_up.weight"])
    check(list(sink3.buffers) == ["blk.0.ffn_up.weight"], "subset streamed extra tensors")
    check(bytes(sink3.buffers["blk.0.ffn_up.weight"]) == payloads["blk.0.ffn_up.weight"],
          "subset bytes mismatch")

    # 4. Invalid inputs raise.
    try:
        stream_tensors(path, HostSink(), chunk_bytes=0)
        failures.append("chunk_bytes=0 should raise")
    except ValueError:
        pass
    try:
        stream_tensors(path, HostSink(), names=["missing.weight"])
        failures.append("unknown tensor name should raise")
    except KeyError:
        pass

    # 5. A corrupt file (declared tensor past EOF) is refused before any read.
    bad = os.path.join(tmp, "truncated.gguf")
    with open(path, "rb") as src, open(bad, "wb") as dst:
        dst.write(src.read()[:-500])
    try:
        stream_tensors(bad, HostSink(), chunk_bytes=256)
        failures.append("truncated file should be refused")
    except ValueError as exc:
        check("refusing to stream" in str(exc), "truncated refusal message wrong")

    # 6. Sink errors propagate and stop the stream.
    class Boom:
        def write(self, name, dst_offset, chunk):
            raise RuntimeError("device full")

        def finish(self, name):
            pass

    try:
        stream_tensors(path, Boom(), chunk_bytes=64)
        failures.append("sink error should propagate")
    except RuntimeError:
        pass

    # 7. Real GPU: stream into CUDA device buffers and read them back byte-exact.
    try:
        cuda = CudaSink(pinned_bytes=300, sizes={n: len(p) for n, p in payloads.items()})
    except RuntimeError as exc:
        failures.append(f"CUDA sink unavailable: {exc}")
        return failures
    stats_gpu = stream_tensors(path, cuda, chunk_bytes=300)
    for name, payload in payloads.items():
        check(cuda.to_bytes(name) == payload, f"{name}: device bytes differ from source")
        check(cuda.finished.get(name) is True, f"{name}: CUDA finish not called")
    check(stats_gpu.bytes_streamed == sum(len(p) for p in payloads.values()),
          "GPU streamed byte total wrong")
    check(str(cuda.device).startswith("cuda"), "device not CUDA")

    return failures


def main(argv=None) -> int:
    failures = _self_test()
    if failures:
        for msg in failures:
            print("FAIL:", msg)
        return 1
    print("self-test checks: 7 groups passed (6 host + 1 CUDA device round trip)")
    print("VRAM_STREAMER_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
