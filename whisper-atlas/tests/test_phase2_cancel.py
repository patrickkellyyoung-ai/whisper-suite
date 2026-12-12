"""Stop/disconnect races using actual K-quant/MoE math and owned KV pages."""
import select
import socket
import struct
import sys
import threading
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.api.phase2_cancel import CancellationStream, Phase2Cancellation
from atlas.cancellation import CancelledError
from atlas.kv.paged_allocator import PagedAllocator
from atlas.quant.k_quants import dequantize


def quant_moe_generation(token, state, started=None, release=None):
    block = struct.pack("<ee", 0.25, 0.125) + bytes([1] * 12) + bytes(range(128))
    weight = dequantize(block, "Q4_K", backend="torch").reshape(16, 16)
    hidden = torch.arange(16, dtype=torch.float32) / 16
    try:
        for _ in range(6):
            token.check()
            experts = torch.stack((weight @ hidden, weight.flip(0) @ hidden))
            gates = torch.softmax(torch.tensor([0.3, 0.7]), 0)
            hidden = (experts * gates[:, None]).sum(0)
            state["steps"] += 1
            if started is not None:
                started.set()
                if not release.wait(5):
                    raise TimeoutError("test failed to release in-flight quant step")
            token.check()
            yield int(hidden.argmax())
    finally:
        state["source_closed"] += 1


def resources():
    pages = PagedAllocator(2, 1)
    pages.alloc("request", 32)
    state = {"steps": 0, "source_closed": 0, "cleanup": 0}

    def cleanup():
        pages.free("request")
        state["cleanup"] += 1

    return pages, state, cleanup


def test_stop_after_first_token_frees_pages_without_another_quant_step():
    pages, state, cleanup = resources()
    manager = Phase2Cancellation()
    stream = manager.start("request", lambda token: quant_moe_generation(token, state), cleanup)
    assert isinstance(next(stream), int) and state["steps"] == 1
    assert manager.stop("request")
    assert pages.leaked() == 0 and manager.active_requests == ()
    with pytest.raises(CancelledError):
        next(stream)
    stream.close()
    assert state == {"steps": 1, "source_closed": 1, "cleanup": 1}


def test_live_socket_disconnect_closes_stream_and_kv_pages():
    pages, state, cleanup = resources()
    client, peer = socket.socketpair()
    try:
        def disconnected():
            readable, _, _ = select.select([client], [], [], 0)
            return bool(readable) and client.recv(1, socket.MSG_PEEK) == b""

        stream = CancellationStream(lambda token: quant_moe_generation(token, state),
                                    cleanup, is_disconnected=disconnected)
        next(stream)
        peer.close()
        with pytest.raises(CancelledError) as error:
            next(stream)
        assert error.value.reason == "client_disconnected"
        assert state["steps"] == 1 and pages.leaked() == 0 and state["cleanup"] == 1
    finally:
        client.close()
        peer.close()


def test_inflight_stop_emits_no_token_and_cleans_at_safe_boundary():
    pages, state, cleanup = resources()
    manager = Phase2Cancellation()
    started, release = threading.Event(), threading.Event()
    stream = manager.start("request", lambda token: quant_moe_generation(
        token, state, started, release), cleanup)
    emitted, cancelled = [], []

    def worker():
        try:
            emitted.append(next(stream))
        except CancelledError as error:
            cancelled.append(error.reason)

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert started.wait(5)
        assert manager.stop("request")
        # Do not free buffers while a quant/MoE operation can still access them.
        assert pages.leaked() == 2 and not stream.closed
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert emitted == [] and cancelled == ["stop_button"]
    assert pages.leaked() == 0 and state["cleanup"] == 1
    assert manager.active_requests == ()


def test_completion_and_context_close_release_once():
    pages, state, cleanup = resources()
    with CancellationStream(lambda token: quant_moe_generation(token, state), cleanup) as stream:
        assert len(list(stream)) == 6
    assert pages.leaked() == 0 and state["cleanup"] == 1
    pages, state, cleanup = resources()
    with CancellationStream(lambda token: quant_moe_generation(token, state), cleanup) as stream:
        next(stream)
    assert pages.leaked() == 0 and state["steps"] == 1 and state["cleanup"] == 1


def test_factory_and_cleanup_failures_are_not_hidden():
    pages, state, cleanup = resources()

    def broken_factory(_token):
        raise ValueError("generation setup failed")

    with pytest.raises(ValueError, match="setup"):
        CancellationStream(broken_factory, cleanup)
    assert pages.leaked() == 0 and state["cleanup"] == 1

    def cleanup_failure():
        raise RuntimeError("KV cleanup failed")

    stream = CancellationStream(lambda _token: iter([1]), cleanup_failure)
    next(stream)
    with pytest.raises(RuntimeError, match="KV cleanup"):
        stream.cancel()


def test_request_isolation_duplicate_and_unknown_stop():
    manager = Phase2Cancellation()
    pages, state, cleanup = resources()
    stream = manager.start("request", lambda token: quant_moe_generation(token, state), cleanup)
    with pytest.raises(ValueError, match="already active"):
        manager.start("request", lambda _token: iter([]), lambda: None)
    with pytest.raises(KeyError, match="not active"):
        manager.stop("unknown")
    other = manager.start("other", lambda _token: iter([42]), lambda: None)
    next(stream)
    manager.stop("request")
    assert next(other) == 42 and not other.token.is_cancelled
    other.close()
    assert pages.leaked() == 0 and manager.active_requests == ()


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("ATLAS_429_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
