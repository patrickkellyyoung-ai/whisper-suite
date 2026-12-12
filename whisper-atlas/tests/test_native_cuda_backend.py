"""ATLAS-201: NativeCudaBackend plugin compliance + registry integration.

Fake-library contract lifecycle (load/forward/unload, error paths), honest
real-library reporting (FFI symbols absent until Epic 10 lands them:
availability False, forward refuses), and registration alongside
cpu-native/torch-cuda in the ATLAS-127 registry with clean fallback
selection. No PyTorch required by the plugin itself.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from atlas.backends.native_cuda import NativeCudaBackend  # noqa: E402
from atlas.backends.registry import default_registry  # noqa: E402
from atlas.errors import BackendFailureError  # noqa: E402
from atlas.interfaces import ExecutionBackend, TensorInfo, TensorSource  # noqa: E402


class TinySource(TensorSource):
    def __init__(self, tensors=None):
        self._tensors = tensors if tensors is not None else [
            TensorInfo("model.embed_tokens.weight", (256, 64), "F32", 0, 65536,
                       "model_f32.gguf")]

    def format_name(self):
        return "gguf"

    def metadata(self):
        return {"architectures": ["LlamaForCausalLM"]}

    def list_tensors(self):
        return list(self._tensors)

    def read_tensor_view(self, name):
        raise NotImplementedError("contract double")

    def close(self):
        pass


class FakeLib:
    def __init__(self):
        self.loaded, self.unloaded, self.forwarded = [], [], []

    def atlas_core_abi_version(self):
        return 1

    def atlas_cuda_load(self, path, profile_json):
        self.loaded.append((path, profile_json))
        return 2000 + len(self.loaded)

    def atlas_cuda_forward(self, native_handle, token_ids):
        self.forwarded.append((native_handle, list(token_ids)))
        return [t + 1 for t in token_ids]

    def atlas_cuda_unload(self, native_handle):
        self.unloaded.append(native_handle)

    def atlas_cuda_device_count(self):
        return 2


def test_fake_library_contract_lifecycle():
    lib = FakeLib()
    be = NativeCudaBackend(library=lib, device_index=1)
    assert isinstance(be, ExecutionBackend)
    assert be.name() == "native-cuda" and be.is_available() is True
    info = be.device_info()
    assert info["device"] == "cuda:1" and info["cuda_device_count"] == 2
    assert info["pytorch_required"] is False and info["ffi_available"] is True
    handle = be.load_model(TinySource(), {"device": "cuda:1"})
    assert lib.loaded[0][0] == "model_f32.gguf"
    assert be.forward(handle, [1, 12, 34]) == [2, 13, 35]
    native = handle.native_handle
    be.unload_model(handle)
    assert lib.unloaded == [native]
    with pytest.raises(ValueError):
        be.forward(handle, [1])
    with pytest.raises(ValueError):
        be.unload_model(handle)


def test_validation_errors():
    be = NativeCudaBackend(library=FakeLib())
    with pytest.raises(TypeError):
        be.load_model(object(), {})
    with pytest.raises(TypeError):
        be.load_model(TinySource(), ["x"])
    with pytest.raises(ValueError):
        be.load_model(TinySource(), {"device": "cpu"})
    with pytest.raises(ValueError):
        be.load_model(TinySource(tensors=[]), {})
    h = be.load_model(TinySource(), {})
    with pytest.raises(ValueError):
        be.forward(h, [])
    with pytest.raises(TypeError):
        be.forward(h, [1, "x"])
    be.unload_model(h)


def test_real_library_reported_honestly():
    be = NativeCudaBackend()
    info = be.device_info()
    assert info["abi_version"] in (1, None)
    available = be.is_available()
    assert available == (info["abi_version"] == 1 and all(info["ffi_symbols"].values()))
    handle = be.load_model(TinySource(), {"device": "cuda:0"})
    if not available:
        with pytest.raises(BackendFailureError):
            be.forward(handle, [1, 2])
    else:
        out = be.forward(handle, [1, 2])
        assert isinstance(out, list) and out
    be.unload_model(handle)


def test_registered_alongside_cpu_native_and_torch_cuda(monkeypatch):
    monkeypatch.setenv("ATLAS_DISABLE_CUDA", "1")
    reg = default_registry()
    assert reg.names() == ["cpu-native", "native-cuda", "torch-cuda"]
    probe = reg.probe_all()
    assert set(probe) == {"cpu-native", "native-cuda", "torch-cuda"}
    assert isinstance(reg.get("native-cuda"), NativeCudaBackend)
    # CUDA disabled (torch): native FFI also absent today -> clean cpu fallback.
    assert reg.select(prefer="cuda").name() == "cpu-native"
    assert reg.select(prefer="cpu").name() == "cpu-native"


def test_no_pytorch_import_in_plugin():
    src = (ROOT / "atlas" / "backends" / "native_cuda.py").read_text(encoding="utf-8")
    assert "import torch" not in src and "from torch" not in src


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: NativeCudaBackend contract (fake FFI) + honest real-lib reporting + registry integration")
        print("ATLAS-201 PASS: NativeCudaBackend plugin registered as native-cuda")
    raise SystemExit(rc)
