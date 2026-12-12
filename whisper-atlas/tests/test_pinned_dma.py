"""ATLAS-354: pinned-memory DMA streaming - integrity, overlap safety and zero leaks.

Real transfers over the real golden fixtures to every available CUDA device
(this machine has two RTX 3050s: cuda:0 and cuda:1). Integrity is checked by
reading each tensor back from the GPU and comparing it, byte for byte, with the
bytes read independently from the file. No temporary files are created and no
weight bytes are copied to disk.

Run: ``python -m pytest tests/test_pinned_dma.py`` or ``python tests/test_pinned_dma.py``
(prints ``ATLAS-354 PASS``).
"""
import gc
import hashlib
import mmap
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

from atlas.backends.pinned_dma import (  # noqa: E402
    PinnedDmaError, PinnedDmaStreamer, TensorSpan, spans_from_source,
)
from atlas.sources.factory import open_tensor_source  # noqa: E402
from fixture_helpers import golden_path, sha256_file  # noqa: E402

Q8_GGUF = golden_path("model_q8_0.gguf")
F32_GGUF = golden_path("model_f32.gguf")
SHARDED = golden_path("sharded_safetensors/model.safetensors.index.json")
NDEV = torch.cuda.device_count()
DEVICES = [f"cuda:{i}" for i in range(min(NDEV, 2))]


def file_bytes(path, offset, nbytes):
    with open(path, "rb") as fh:
        fh.seek(offset)
        return fh.read(nbytes)


def spans(path):
    src = open_tensor_source(path)
    try:
        return spans_from_source(src)
    finally:
        src.close()


def to_bytes(t):
    return t.cpu().numpy().tobytes()


def fixture_hashes():
    return {str(p): sha256_file(p) for p in (Q8_GGUF, F32_GGUF)}


@pytest.mark.parametrize("device", DEVICES)
def test_every_packed_tensor_arrives_bit_exact(device):
    """Q8_0 GGUF (packed quantized) + sharded safetensors, tiny slots so the ring wraps many times."""
    for path in (Q8_GGUF, SHARDED):
        sp = spans(path)
        assert len(sp) == 21
        with PinnedDmaStreamer([device], slot_bytes=1000, n_slots=3) as st:
            for s in sp:
                t = st.stream(s, device, hash_source=True)
                assert t.dtype == torch.uint8 and t.shape == (s.nbytes,) and str(t.device) == device
                want = file_bytes(s.path, s.offset, s.nbytes)
                assert to_bytes(t) == want, f"{s.name} corrupted on {device}"
            stt = st.stats()
            assert stt["chunks"] > len(sp), "tensors must have been split across several slots"
            assert stt["bytes_streamed"] == sum(s.nbytes for s in sp)


def test_source_hash_matches_what_reached_the_gpu():
    s = max(spans(Q8_GGUF), key=lambda x: x.nbytes)
    with PinnedDmaStreamer([DEVICES[0]], slot_bytes=777, n_slots=2) as st:
        h = st.submit(s, DEVICES[0], hash_source=True)
        dev = h.result()
        assert h.source_sha256 == hashlib.sha256(to_bytes(dev)).hexdigest()
        assert h.source_sha256 == hashlib.sha256(file_bytes(s.path, s.offset, s.nbytes)).hexdigest()


@pytest.mark.parametrize("slot_bytes", [1, 7, 4096, 65536, 10_000_000])
def test_chunk_size_never_changes_the_result(slot_bytes):
    s = [x for x in spans(F32_GGUF) if x.nbytes >= 8192][0]
    want = file_bytes(s.path, s.offset, s.nbytes)
    n_slots = 2 if slot_bytes == 1 else 3
    sp = TensorSpan(s.name, s.path, s.offset, min(s.nbytes, 2000) if slot_bytes == 1 else s.nbytes)
    with PinnedDmaStreamer([DEVICES[0]], slot_bytes=slot_bytes, n_slots=n_slots) as st:
        got = to_bytes(st.stream(sp, DEVICES[0]))
    assert got == want[:sp.nbytes]


def test_ring_slots_are_not_overwritten_while_in_flight():
    """Back-to-back transfers through only 2 tiny slots: any premature reuse corrupts data."""
    sp = spans(F32_GGUF)
    with PinnedDmaStreamer([DEVICES[0]], slot_bytes=512, n_slots=2) as st:
        handles = [st.submit(s, DEVICES[0]) for s in sp]  # all queued before any result() is read
        for s, h in zip(sp, handles):
            assert to_bytes(h.result()) == file_bytes(s.path, s.offset, s.nbytes), s.name
        assert st.stats()["live_handles"] == 0


def test_ring_waits_for_inflight_copies_while_the_gpu_is_busy():
    """Deterministic overlap check: park a sleep kernel on the copy stream so every H2D copy
    is still pending when the host wants the slot back. Without the per-slot event wait the
    host would overwrite pinned memory that the GPU has not read yet and the data corrupts."""
    s = max(spans(F32_GGUF), key=lambda x: x.nbytes)
    want = file_bytes(s.path, s.offset, s.nbytes)
    with PinnedDmaStreamer([DEVICES[0]], slot_bytes=512, n_slots=2) as st:
        ring = st._rings[int(DEVICES[0].split(":")[1])]
        with torch.cuda.device(ring.index), torch.cuda.stream(ring.stream):
            torch.cuda._sleep(300_000_000)  # copy stream is busy; queued copies cannot start yet
        h = st.submit(s, DEVICES[0])
        assert st.stats()["chunks"] >= 8, "transfer must span many more chunks than slots"
        assert to_bytes(h.result()) == want, "pinned slot was overwritten before its copy ran"
        assert st.stats()["slot_waits"] > 0, "the ring never had to wait, so the test did not stress it"


@pytest.mark.skipif(NDEV < 2, reason="needs two GPUs")
def test_two_gpus_concurrently_with_independent_rings():
    sp = spans(Q8_GGUF) + [TensorSpan("shard_" + s.name, s.path, s.offset, s.nbytes) for s in spans(SHARDED)]
    with PinnedDmaStreamer(["cuda:0", "cuda:1"], slot_bytes=2048, n_slots=3) as st:
        out = st.stream_many(sp, hash_source=True)
        assert set(out) == {s.name for s in sp}
        placed = {str(t.device) for t in out.values()}
        assert placed == {"cuda:0", "cuda:1"}, "round-robin must use both GPUs"
        for s in sp:
            assert to_bytes(out[s.name]) == file_bytes(s.path, s.offset, s.nbytes), s.name
        assert st.stats()["devices"] == ["cuda:0", "cuda:1"]


def test_read_only_mmap_and_no_file_changes():
    before = fixture_hashes()
    with PinnedDmaStreamer([DEVICES[0]], slot_bytes=4096, n_slots=2) as st:
        for s in spans(F32_GGUF):
            st.stream(s, DEVICES[0])
        (fh, mm), = [v for v in st._maps.values()]  # one mapping, opened read-only
        with pytest.raises((TypeError, ValueError)):
            mm[0:1] = b"\x00"
    assert fixture_hashes() == before, "fixtures must be byte-for-byte unchanged"


def test_zero_leaks_after_many_transfers_and_close():
    dev = torch.device(DEVICES[0])
    gc.collect()
    torch.cuda.synchronize(dev)
    base = torch.cuda.memory_allocated(dev)
    sp = spans(Q8_GGUF)
    st = PinnedDmaStreamer([DEVICES[0]], slot_bytes=2048, n_slots=3)
    pinned = st.stats()["pinned_bytes"]
    assert pinned == 2048 * 3
    for _ in range(40):
        for s in sp:
            t = st.stream(s, DEVICES[0])
            del t
    gc.collect()
    torch.cuda.synchronize(dev)
    assert torch.cuda.memory_allocated(dev) == base, "device memory grew across 840 transfers"
    stt = st.stats()
    assert stt["live_handles"] == 0 and stt["open_maps"] == 1 and stt["pinned_bytes"] == pinned
    st.close()
    after = st.stats()
    assert after["closed"] and after["open_maps"] == 0 and after["live_handles"] == 0
    assert st._rings[0].slots == [] and st._rings[0].views == [], "pinned slots must be released"
    st.close()  # idempotent
    gc.collect()
    torch.cuda.synchronize(dev)
    assert torch.cuda.memory_allocated(dev) == base


def test_results_stay_valid_after_the_streamer_closes():
    s = spans(Q8_GGUF)[3]
    st = PinnedDmaStreamer([DEVICES[0]], slot_bytes=1024, n_slots=2)
    t = st.stream(s, DEVICES[0])
    st.close()
    assert to_bytes(t) == file_bytes(s.path, s.offset, s.nbytes)


def test_dropping_a_handle_without_result_is_safe():
    sp = spans(F32_GGUF)
    with PinnedDmaStreamer([DEVICES[0]], slot_bytes=700, n_slots=2) as st:
        for s in sp[:5]:
            st.submit(s, DEVICES[0])  # never collected
        ok = st.stream(sp[6], DEVICES[0])
        assert to_bytes(ok) == file_bytes(sp[6].path, sp[6].offset, sp[6].nbytes)
    gc.collect()
    torch.cuda.synchronize()


def test_use_after_close_and_bad_arguments_fail_before_touching_the_gpu():
    s = spans(Q8_GGUF)[0]
    dev = torch.device(DEVICES[0])
    torch.cuda.synchronize(dev)
    base = torch.cuda.memory_allocated(dev)
    st = PinnedDmaStreamer([DEVICES[0]], slot_bytes=1024, n_slots=2)
    size = Path(s.path).stat().st_size
    with pytest.raises(ValueError):
        st.stream(TensorSpan("x", s.path, size - 4, 100), DEVICES[0])  # past EOF
    with pytest.raises(ValueError):
        st.stream(TensorSpan("x", s.path, -1, 4), DEVICES[0])
    with pytest.raises(FileNotFoundError):
        st.stream(TensorSpan("x", str(ROOT / "no_such_file.bin"), 0, 4), DEVICES[0])
    with pytest.raises(ValueError):
        st.stream(s, "cpu")
    with pytest.raises(ValueError):
        st.stream(s, "cuda:63")
    with pytest.raises(ValueError):
        st.stream_many([s, s], DEVICES)  # duplicate names
    assert torch.cuda.memory_allocated(dev) == base, "failed requests must not allocate device memory"
    st.close()
    with pytest.raises(PinnedDmaError):
        st.stream(s, DEVICES[0])
    for kw in ({"slot_bytes": 0}, {"n_slots": 1}):
        with pytest.raises(ValueError):
            PinnedDmaStreamer([DEVICES[0]], **kw)
    with pytest.raises(ValueError):
        PinnedDmaStreamer([])
    with pytest.raises(ValueError):
        PinnedDmaStreamer(["cpu"])


def test_zero_length_tensor_and_cli_roundtrip(capsys):
    with PinnedDmaStreamer([DEVICES[0]]) as st:
        t = st.stream(TensorSpan("empty", str(Q8_GGUF), 0, 0), DEVICES[0])
        assert t.numel() == 0 and str(t.device) == DEVICES[0]
    from atlas.backends.pinned_dma import main
    assert main([str(Q8_GGUF), "--slot-bytes", "4096"]) == 0
    assert "OK" in capsys.readouterr().out


def test_streamed_q8_weights_equal_the_zero_copy_mmap_view():
    """Cross-check against the existing ATLAS-128 mmap bridge (a separate reader)."""
    from atlas.backends.torch_bridge import MmapBridge
    src = open_tensor_source(Q8_GGUF)
    try:
        with MmapBridge() as bridge, PinnedDmaStreamer([DEVICES[0]], slot_bytes=3000, n_slots=3) as st:
            for info, span in zip(src.list_tensors(), spans_from_source(src)):
                view = bridge.tensor(src, info)
                got = st.stream(span, DEVICES[0])
                assert got.cpu().numpy().tobytes() == view.numpy().tobytes(), info.name
    finally:
        src.close()


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-p", "no:cacheprovider"])
    if rc == 0:
        print("PASS: pinned-ring DMA delivers every packed tensor bit-exact to " + ", ".join(DEVICES) + " with zero leaks")
        print("ATLAS-354 PASS")
    raise SystemExit(rc)
