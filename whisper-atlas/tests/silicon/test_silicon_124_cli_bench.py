"""Token/timing accounting and CLI routing tests for model benchmarks."""
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.cli_bench import benchmark_alias, measure_stream
from atlas.silicon.cli_backends import main as silicon_main


class StreamRuntime:
    def __init__(self):
        self.total_tokens_generated = 0
        self._loaded = {}
        self.loaded_aliases = []
        self.unloaded_aliases = []

    def load_model(self, alias):
        self.loaded_aliases.append(alias)
        self._loaded[alias] = type("Loaded", (), {"device": "test-cpu"})()

    def unload_model(self, alias):
        self.unloaded_aliases.append(alias)
        self._loaded.pop(alias, None)

    def generate_chat_stream(self, alias, messages, *, max_tokens, temperature):
        assert alias and messages[0]["role"] == "user" and temperature == 0.0
        for token in range(min(max_tokens, 4)):
            self.total_tokens_generated += 1
            yield f"piece-{token}"


def test_measure_uses_runtime_token_counter_and_real_elapsed_interval():
    runtime = StreamRuntime()
    row = measure_stream(runtime, "tiny", "hello", max_tokens=3)
    assert row.generated_tokens == 3
    assert row.stream_chunks == 3
    assert row.ttft_seconds >= 0 and row.total_seconds >= row.ttft_seconds
    assert row.tokens_per_second > 0
    assert row.token_count_source == "AtlasRuntimeManager.total_tokens_generated"


def test_alias_benchmark_repeats_and_unloads_model():
    runtime = StreamRuntime()
    report = benchmark_alias("demo", prompt="hi", max_tokens=2, repeats=2,
                             runtime_factory=lambda: runtime)
    assert runtime.loaded_aliases == ["demo"] and runtime.unloaded_aliases == ["demo"]
    assert report["device"] == "test-cpu"
    assert len(report["measurements"]) == 2
    assert report["mean_tokens_per_second"] > 0


def test_invalid_stream_metadata_is_rejected():
    with pytest.raises(ValueError):
        benchmark_alias("demo", repeats=0, runtime_factory=StreamRuntime)
    with pytest.raises(ValueError):
        measure_stream(StreamRuntime(), "demo", " ", max_tokens=1)


def test_atlas_silicon_bench_routes_arguments(capsys):
    report = {"alias": "demo", "device": "CPU", "measurements": [],
              "mean_ttft_seconds": 0.1, "mean_tokens_per_second": 2.0}
    with patch("atlas.silicon.cli_bench.benchmark_alias", return_value=report):
        assert silicon_main(["bench", "demo", "--json"]) == 0
    output = capsys.readouterr().out
    assert '"alias": "demo"' in output and "SILICON-124 PASS" in output


def main():
    runtime = StreamRuntime()
    assert measure_stream(runtime, "tiny", "smoke", max_tokens=2).generated_tokens == 2
    report = benchmark_alias("demo", prompt="smoke", max_tokens=2, repeats=1,
                             runtime_factory=StreamRuntime)
    assert report["measurements"][0]["generated_tokens"] == 2
    print("SILICON-124 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
