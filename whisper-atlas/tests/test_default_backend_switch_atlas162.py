"""ATLAS3-162: native backend is the API runtime's preferred model loader."""
from __future__ import annotations

import collections
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas.api import app
from atlas.interfaces import ExecutionBackend
from atlas.native.cutover.default_backend_switch import NativeBackendPlugin


class Source:
    def __init__(self):
        self.closed = False

    def list_tensors(self):
        return [object()]

    def close(self):
        self.closed = True


class Tokenizer:
    def encode_chat(self, messages):
        return [10, 11]

    def stop_ids(self):
        return {0}

    def decode_tokens(self, ids):
        return ",".join(map(str, ids))


class Backend(ExecutionBackend):
    def __init__(self):
        self.unloaded = []
        self.calls = []

    def name(self):
        return "cpu-native"

    def device_info(self):
        return {"device": "cpu"}

    def is_available(self):
        return True

    def load_model(self, source, profile):
        assert source.list_tensors()
        assert profile["format"] == "safetensors"
        return object()

    def unload_model(self, handle):
        self.unloaded.append(handle)

    def forward(self, handle, token_ids, kv_cache=None):
        self.calls.append(list(token_ids))
        return [0.0, 0.25, 3.0]


def test_plugin_generates_from_native_logits_and_closes_resources():
    backend = Backend()
    source = Source()
    plugin = NativeBackendPlugin(backend, Tokenizer()).load(source, {"format": "safetensors"})
    assert list(plugin.chat_stream([{"role": "user", "content": "hi"}],
                                   max_tokens=2, temperature=0)) == ["2,2"]
    assert backend.calls == [[10, 11], [10, 11, 2]]
    handle = plugin._handle
    plugin.close()
    assert backend.unloaded == [handle]
    assert source.closed
    assert plugin._closed


@pytest.mark.parametrize("logits", [[], [float("nan"), 0.0]])
def test_sampler_rejects_invalid_backend_logits(logits):
    with pytest.raises(ValueError, match="logits"):
        NativeBackendPlugin._sample(logits, 0.7, 0.95, __import__("random").Random(0))


def test_runtime_load_model_prefers_native_plugin(monkeypatch):
    backend = Backend()
    source = Source()
    record = SimpleNamespace(alias="tiny", model_id="tiny-id", canonical_path="tiny.safetensors",
                             model_format="safetensors", total_bytes=64)
    monkeypatch.setattr(app, "open_tensor_source", lambda _: source)
    monkeypatch.setattr(app, "_load_tokenizer", lambda _: Tokenizer())
    runtime = app.AtlasRuntimeManager.__new__(app.AtlasRuntimeManager)
    runtime.registry = SimpleNamespace(get_model=lambda _: record)
    runtime.native_backend = NativeBackendPlugin(backend)
    runtime._lock = threading.RLock()
    runtime._loaded = {}
    runtime._logs = collections.deque(maxlen=20)
    runtime.log = lambda level, component, message: runtime._logs.append(message)
    loaded = runtime.load_model("tiny")
    assert loaded.model is loaded.source
    assert loaded.model.backend is backend
    assert loaded.device == "cpu"
    assert "native backend" in runtime._logs[-1]
    loaded.source.close()
    assert source.closed


def main() -> int:
    import pytest
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider", "-p", "no:tmpdir"])
    if result == 0:
        print("ATLAS3_162_R2_OK")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
