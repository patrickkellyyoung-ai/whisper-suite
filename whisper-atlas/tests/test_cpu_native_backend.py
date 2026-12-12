import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.backends.cpu_native import CpuNativeBackend  # noqa: E402
from atlas.errors import BackendFailureError  # noqa: E402
from atlas.interfaces import TensorInfo, TensorSource  # noqa: E402


class TinySource(TensorSource):
    """Real TensorSource double over the golden safetensors header."""

    def __init__(self, tensors=None):
        self._tensors = tensors if tensors is not None else [
            TensorInfo("model.embed_tokens.weight", (256, 64), "F32", 0, 65536,
                       "single_safetensors/model.safetensors")]

    def format_name(self):
        return "safetensors"

    def metadata(self):
        return {"architectures": ["LlamaForCausalLM"]}

    def list_tensors(self):
        return list(self._tensors)

    def read_tensor_view(self, name):
        raise NotImplementedError("contract double: views not used by backend")

    def close(self):
        pass


class FakeLib:
    """Injectable stand-in for the atlas_core CDLL (same callables)."""

    def __init__(self):
        self.loaded = []
        self.unloaded = []
        self.forwarded = []

    def atlas_core_abi_version(self):
        return 1

    def atlas_cpu_load(self, path, profile_json):
        self.loaded.append((path, profile_json))
        return 1000 + len(self.loaded)

    def atlas_cpu_forward(self, native_handle, token_ids):
        self.forwarded.append((native_handle, list(token_ids)))
        # Deterministic echo+1 stand-in, clearly a test double at this layer:
        # the wrapper's job is plumbing/validation, not logits.
        return [t + 1 for t in token_ids]

    def atlas_cpu_unload(self, native_handle):
        self.unloaded.append(native_handle)
        return 0


def test_contract_with_fake_library_load_forward_unload():
    lib = FakeLib()
    be = CpuNativeBackend(library=lib)
    assert be.name() == "cpu-native"
    assert be.is_available() is True
    info = be.device_info()
    assert info["abi_version"] == 1 and info["ffi_available"] is True
    assert info["pytorch_required"] is False

    handle = be.load_model(TinySource(), {"device": "cpu", "context_len": 256})
    assert lib.loaded and lib.loaded[0][0] == "single_safetensors/model.safetensors"
    assert be.forward(handle, [1, 12, 34]) == [2, 13, 35]
    assert be.device_info()["live_handles"] == 1

    native = handle.native_handle
    be.unload_model(handle)
    assert lib.unloaded == [native]  # released exactly once, with the opened handle
    assert be.device_info()["live_handles"] == 0
    with pytest.raises(ValueError) as exc:
        be.forward(handle, [1])
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        be.unload_model(handle)  # double unload is an error, not a no-op


    assert isinstance(exc.value, ValueError)
def test_validation_errors_are_honest():
    be = CpuNativeBackend(library=FakeLib())
    with pytest.raises(TypeError) as exc:
        be.load_model(object(), {})
    assert isinstance(exc.value, TypeError)
    with pytest.raises(TypeError) as exc:
        be.load_model(TinySource(), ["not-a-dict"])
    assert isinstance(exc.value, TypeError)
    with pytest.raises(ValueError) as exc:
        be.load_model(TinySource(), {"device": "cuda"})
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        be.load_model(TinySource(tensors=[]), {})
    assert isinstance(exc.value, ValueError)
    handle = be.load_model(TinySource(), {})
    with pytest.raises(ValueError) as exc:
        be.forward(handle, [])
    assert isinstance(exc.value, ValueError)
    with pytest.raises(TypeError) as exc:
        be.forward(handle, [1, "x"])
    assert isinstance(exc.value, TypeError)
    with pytest.raises(ValueError) as exc:
        be.forward(object(), [1])
    assert isinstance(exc.value, ValueError)
    be.unload_model(handle)


def test_real_library_is_reported_honestly():
    """Against the real built DLL: ABI probe is real; FFI presence/absence is not hidden.

    Since ATLAS-117 landed, the real FFI exists but only opens GGUF files:
    loading the safetensors TinySource must raise BackendFailureError, while
    a GGUF source loads and forwards finite logits.
    """
    be = CpuNativeBackend()
    info = be.device_info()
    # Either the workspace DLL exists (abi 1) or it does not (None) — never faked.
    assert info["abi_version"] in (1, None)
    available = be.is_available()
    assert available == (info["abi_version"] == 1 and all(info["ffi_symbols"].values()))
    if not available:
        handle = be.load_model(TinySource(), {"device": "cpu"})
        with pytest.raises(BackendFailureError) as exc:
            be.forward(handle, [1, 2])
        assert isinstance(exc.value, BackendFailureError)
        be.unload_model(handle)
        return
    with pytest.raises(BackendFailureError) as exc:
        be.load_model(TinySource(), {"device": "cpu"})  # safetensors path: GgufReader refuses
    assert isinstance(exc.value, BackendFailureError)
    from test_cpu_q8_golden import GGUFSource
    from fixture_helpers import golden_path
    handle = be.load_model(GGUFSource(golden_path("model_f32.gguf")), {"device": "cpu"})
    out = be.forward(handle, [1, 2])
    assert isinstance(out, list) and len(out) == 256
    assert all(isinstance(x, float) and x == x for x in out)
    be.unload_model(handle)


def test_no_pytorch_imported():
    # Source-level check only: in a full-suite process other tests legitimately
    # import torch into sys.modules, so a process-global assertion is order-
    # dependent. The contract is that cpu_native.py itself never imports torch.
    src = (ROOT / "atlas" / "backends" / "cpu_native.py").read_text(encoding="utf-8")
    assert "import torch" not in src and "from torch" not in src


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: CpuNativeBackend contract (fake FFI lifecycle + honest real-DLL "
              "reporting, no PyTorch)")
        print("ATLAS-118 PASS: CpuNativeBackend implements ExecutionBackend over atlas_core FFI")
    raise SystemExit(rc)
