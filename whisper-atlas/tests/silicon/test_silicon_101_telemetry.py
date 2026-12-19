import sys
import time
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas.silicon.telemetry import TelemetryStream
from atlas.silicon.nvrtc_driver import get_driver


def test_cpu_ttft_decode_rate_excludes_real_consumer_backpressure():
    def producer():
        time.sleep(0.02)
        previous = 7
        for _ in range(4):
            time.sleep(0.01)
            previous = (previous * 17 + 11) % 97
            yield previous

    stream = TelemetryStream(producer)
    before = time.perf_counter_ns()
    first = next(stream)
    first_return = time.perf_counter_ns()
    actual = [first]
    for token in stream:
        actual.append(token)
        time.sleep(0.04)
    after = time.perf_counter_ns()
    expected, previous = [], 7
    for _ in range(4):
        previous = (previous * 17 + 11) % 97
        expected.append(previous)
    assert actual == expected
    metrics = stream.snapshot()
    assert 20 <= metrics["ttft_ms"] <= (first_return - before) / 1e6
    assert metrics["decode_tokens_per_second"] > metrics["stream_tokens_per_second"]
    assert metrics["producer_elapsed_ms"] < metrics["elapsed_ms"] <= (after - before) / 1e6
    assert metrics["completion_tokens"] == len(expected)
    assert metrics["status"] == "completed" and metrics["memory"] is None


@pytest.mark.parametrize("device", [0, 1])
def test_live_nvrtc_token_math_and_memory(device):
    assert torch.cuda.device_count() >= 2, "requires the two live CUDA devices"
    bridge = get_driver()
    source = 'extern "C" __global__ void step(int* out, int previous, int vocab) { out[0] = (previous * 17 + 11) % vocab; }'
    function = bridge.get_function(source, "step", device_idx=device)
    with torch.cuda.device(device):
        resident = torch.ones(1024 * 1024, device=f"cuda:{device}")
        output = torch.empty(1, dtype=torch.int32, device=f"cuda:{device}")

        def producer():
            previous = 7
            for _ in range(6):
                bridge.launch(function, (1, 1, 1), (1, 1, 1), [output, previous, 97],
                              stream_ptr=torch.cuda.current_stream(device).cuda_stream)
                previous = output.item()
                yield previous

        stream = TelemetryStream(producer, device=device)
        actual = list(stream)
        metrics = stream.snapshot()
        expected, previous = [], 7
        for _ in range(6):
            previous = (previous * 17 + 11) % 97
            expected.append(previous)
        assert actual == expected
        assert metrics["ttft_ms"] > 0 and metrics["decode_tokens_per_second"] > 0
        memory = metrics["memory"]
        assert memory["device"] == device
        assert 0 < memory["free_bytes"] <= memory["total_bytes"]
        assert memory["torch_allocated_bytes"] >= resident.numel() * resident.element_size()
        assert memory["used_bytes"] == memory["total_bytes"] - memory["free_bytes"]
        assert metrics["peak_sampled_vram_used_bytes"] >= memory["used_bytes"]
        print(f"SILICON-101 CUDA:{device}: {metrics}")


def test_empty_single_cancel_and_original_failure():
    empty = TelemetryStream(lambda: iter(()))
    assert list(empty) == []
    assert empty.snapshot()["ttft_ms"] is None
    single = TelemetryStream(lambda: iter((4,)))
    assert list(single) == [4]
    assert single.snapshot()["decode_tokens_per_second"] is None
    closed = []

    def cancellable():
        try:
            yield 4
            yield 5
        finally:
            closed.append("released")

    with TelemetryStream(cancellable) as stream:
        assert next(stream) == 4
    assert closed == ["released"] and stream.snapshot()["status"] == "cancelled"
    assert list(stream) == []
    failure = RuntimeError("actual producer failure")

    def failing():
        yield 2
        raise failure

    stream = TelemetryStream(failing)
    assert next(stream) == 2
    with pytest.raises(RuntimeError) as error:
        next(stream)
    assert error.value is failure
    assert stream.snapshot()["status"] == "failed"
    for invalid in (True, -1, 1.5):
        stream = TelemetryStream(lambda: iter((invalid,)))
        with pytest.raises(ValueError, match="token IDs"):
            next(stream)
        assert stream.snapshot()["completion_tokens"] == 0
    stream = TelemetryStream(lambda: next(iter(())))
    with pytest.raises(RuntimeError, match="outside token iteration"):
        next(stream)
    assert stream.snapshot()["status"] == "failed"


def main() -> int:
    code = pytest.main([__file__, "-q", "-s"])
    if code == 0:
        print("SILICON-101 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
