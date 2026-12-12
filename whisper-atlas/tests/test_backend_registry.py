import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.backends.registry import (  # noqa: E402
    BackendRegistry,
    NoAvailableBackendError,
    default_registry,
)
from atlas.interfaces import ExecutionBackend  # noqa: E402


class FakeBackend(ExecutionBackend):
    def __init__(self, name, available=True):
        self._name, self._available = name, available

    def name(self):
        return self._name

    def device_info(self):
        return {"name": self._name, "available": self._available}

    def is_available(self):
        return self._available

    def load_model(self, source, profile):
        return ("fake-handle", self._name)

    def unload_model(self, handle):
        self._unloaded = True

    def forward(self, handle, token_ids, kv_cache=None):
        return list(token_ids)


def test_defaults_register_cpu_native_and_torch_cuda():
    reg = default_registry()
    assert reg.names() == ["cpu-native", "native-cuda", "torch-cuda"]
    probe = reg.probe_all()
    assert set(probe) == {"cpu-native", "native-cuda", "torch-cuda"}
    assert isinstance(probe["cpu-native"]["available"], bool)
    assert isinstance(probe["torch-cuda"]["device_info"], dict)


def test_cuda_disabled_falls_back_to_cpu_native_cleanly(monkeypatch):
    monkeypatch.setenv("ATLAS_DISABLE_CUDA", "1")
    reg = default_registry()
    assert reg.probe_all()["torch-cuda"]["available"] is False
    assert reg.select(prefer="cuda").name() == "cpu-native"
    assert reg.select({"prefer": "auto"}).name() == "cpu-native"
    assert reg.select(prefer="cpu").name() == "cpu-native"


def test_select_picks_available_cuda_when_present():
    reg = BackendRegistry()
    reg.register(FakeBackend("cpu-native", available=True))
    reg.register(FakeBackend("torch-cuda", available=True))
    assert reg.select(prefer="cuda").name() == "torch-cuda"
    assert reg.select(prefer="auto").name() == "torch-cuda"
    assert reg.select(prefer="cpu").name() == "cpu-native"
    assert reg.select_best({"device": "cuda"}).name() == "torch-cuda"


def test_strict_raises_when_nothing_available():
    reg = BackendRegistry()
    reg.register(FakeBackend("cpu-native", available=False))
    reg.register(FakeBackend("torch-cuda", available=False))
    with pytest.raises(NoAvailableBackendError) as exc:
        reg.select(prefer="auto", strict=True)
    assert isinstance(exc.value, NoAvailableBackendError)
    # Non-strict still falls back cleanly to cpu-native (acceptance behavior).
    assert reg.select(prefer="cuda").name() == "cpu-native"


def test_registration_rules():
    reg = BackendRegistry()
    reg.register(FakeBackend("cpu-native"))
    with pytest.raises(ValueError) as exc:
        reg.register(FakeBackend("cpu-native"))
    assert isinstance(exc.value, ValueError)
    reg.register(FakeBackend("cpu-native", available=False), replace=True)
    assert reg.get("cpu-native").is_available() is False
    with pytest.raises(KeyError) as exc:
        reg.get("nope")
    assert isinstance(exc.value, KeyError)
    with pytest.raises(TypeError) as exc:
        reg.register(object())
    assert isinstance(exc.value, TypeError)
    with pytest.raises(ValueError) as exc:
        reg.select(prefer="tpu")


    assert isinstance(exc.value, ValueError)
if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: registry probes cpu-native/torch-cuda, CUDA-disabled falls back to cpu-native")
        print("ATLAS-127 PASS: BackendRegistry registers, probes, and auto-selects backends")
    raise SystemExit(rc)
