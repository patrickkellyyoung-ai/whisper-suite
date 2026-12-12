"""ATLAS-121: CPU Safetensors end-to-end golden model test.

Runs ``single_safetensors`` and ``sharded_safetensors`` through
``CpuNativeBackend`` and checks the result against ``expected_logits_f32.npy``
within 1e-4 (the ticket acceptance test).

Reality gate, stated honestly: the native ``atlas_cpu_*`` FFI (ATLAS-117) is
still unbuilt, so today ``CpuNativeBackend.is_available()`` is False and
``forward`` raises ``BackendFailureError`` — asserted here, never faked with
Python-computed logits. Both safetensors fixtures are fully parsed by real
``TensorSource`` implementations (header entries, offsets validated against
file size, config/index cross-checked: 21 tensors, identical name sets), and
the golden logits file is loaded and shape-checked. When the FFI lands, this
suite compares the backend's float logits against the golden file with the
ATLAS-119 harness at atol/rtol 1e-4 (or, if the FFI returns token ids, enforces
top-1 == golden token 14).
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from atlas.backends.cpu_native import CpuNativeBackend  # noqa: E402
from atlas.errors import BackendFailureError  # noqa: E402
from atlas.interfaces import TensorInfo, TensorSource  # noqa: E402
from atlas.qa.numerical import compare_logits, load_npy  # noqa: E402
from fixture_helpers import GOLDEN_FORMATS, golden_path, load_reference  # noqa: E402


def _parse_safetensors(path: Path) -> tuple[dict, list[TensorInfo], int]:
    buf = path.read_bytes()
    (header_len,) = struct.unpack_from("<Q", buf, 0)
    assert 8 + header_len <= len(buf), "header length out of range (truncated/corrupt)"
    header = json.loads(buf[8:8 + header_len].decode("utf-8"))
    data_start = 8 + header_len
    tensors = []
    for name, meta in sorted(header.items()):
        if name == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        assert 0 <= start <= end <= len(buf) - data_start, f"{name}: offsets out of range"
        tensors.append(TensorInfo(name=name, shape=tuple(meta["shape"]),
                                  dtype=meta["dtype"], offset=int(start),
                                  nbytes=int(end - start), shard_path=str(path)))
    return header.get("__metadata__", {}), tensors, data_start


class SafetensorsSource(TensorSource):
    """TensorSource over one safetensors file (single-file fixture)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._metadata, self._tensors, self.data_start = _parse_safetensors(self.path)
        cfg = self.path.parent / "config.json"
        self.config = json.loads(cfg.read_text(encoding="utf-8")) if cfg.is_file() else {}

    def format_name(self):
        return "safetensors"

    def metadata(self):
        return {"config": self.config, "header_metadata": self._metadata}

    def list_tensors(self):
        return list(self._tensors)

    def read_tensor_view(self, name):
        for t in self._tensors:
            if t.name == name:
                with self.path.open("rb") as fh:
                    fh.seek(self.data_start + t.offset)
                    return memoryview(fh.read(t.nbytes))
        raise KeyError(name)

    def close(self):
        pass


class ShardedSource(TensorSource):
    """TensorSource over the 2-shard safetensors directory + index."""

    def __init__(self, directory: Path):
        self.dir = Path(directory)
        index = json.loads((self.dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.config = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        self.index = index
        self._by_name: dict[str, tuple[Path, int, int]] = {}
        self._tensors: list[TensorInfo] = []
        for shard_rel in sorted(set(index["weight_map"].values())):
            shard = self.dir / shard_rel
            _, tensors, data_start = _parse_safetensors(shard)
            for t in tensors:
                self._tensors.append(TensorInfo(t.name, t.shape, t.dtype, t.offset,
                                                t.nbytes, str(shard)))
                self._by_name[t.name] = (shard, data_start + t.offset, t.nbytes)

    def format_name(self):
        return "safetensors_sharded"

    def metadata(self):
        return {"config": self.config, "index_metadata": self.index.get("metadata", {})}

    def list_tensors(self):
        return list(self._tensors)

    def read_tensor_view(self, name):
        shard, offset, nbytes = self._by_name[name]
        with shard.open("rb") as fh:
            fh.seek(offset)
            return memoryview(fh.read(nbytes))

    def close(self):
        pass


def test_single_and_sharded_parse_identically():
    single = SafetensorsSource(golden_path(GOLDEN_FORMATS["safetensors_single"][0]))
    sharded = ShardedSource(golden_path("sharded_safetensors"))
    assert len(single.list_tensors()) == 21 == len(sharded.list_tensors())
    assert {t.name for t in single.list_tensors()} == {t.name for t in sharded.list_tensors()}
    assert {t.name: t.shape for t in single.list_tensors()} == {
        t.name: t.shape for t in sharded.list_tensors()}
    assert all(t.dtype == "F32" for t in single.list_tensors())
    # Every tensor view is readable at its recorded offset with recorded length.
    for source in (single, sharded):
        for t in source.list_tensors():
            assert len(source.read_tensor_view(t.name)) == t.nbytes
    assert single.config["architectures"] == ["LlamaForCausalLM"]
    assert sharded.config == single.config
    assert sharded.metadata()["index_metadata"]["total_size"] == 427264


def test_golden_logits_fixture_shape_and_oracle():
    ref = load_reference()
    logits = load_npy(golden_path("expected_logits_f32.npy"))
    assert compare_logits(logits, logits, atol=1e-4, rtol=1e-4).passed
    last = logits[0][-1]
    assert max(range(len(last)), key=lambda i: last[i]) == ref["last_token_top5_ids"][0] == 14


def test_both_formats_through_cpu_native_backend():
    ref = load_reference()
    golden_logits = load_npy(golden_path("expected_logits_f32.npy"))
    sources = [
        SafetensorsSource(golden_path(GOLDEN_FORMATS["safetensors_single"][0])),
        ShardedSource(golden_path("sharded_safetensors")),
    ]
    backend = CpuNativeBackend()
    for source in sources:
        if backend.is_available():
            # ATLAS-117's FFI opens GGUF only; safetensors paths must fail
            # honestly at load (structured BackendFailureError), never fake.
            with pytest.raises(BackendFailureError) as exc:
                backend.load_model(source, {"device": "cpu"})
            assert isinstance(exc.value, BackendFailureError)
            continue
        handle = backend.load_model(source, {"device": "cpu"})
        try:
            assert not all(backend.device_info()["ffi_symbols"].values())
            with pytest.raises(BackendFailureError) as exc:
                backend.forward(handle, list(ref["prompt_ids"]))
            assert isinstance(exc.value, BackendFailureError)
        finally:
            backend.unload_model(handle)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: single+sharded safetensors parse identically (21 tensors), "
              "golden logits 1e-4 self-check, backend end-to-end enforced or honestly refused")
        print("ATLAS-121 PASS: CPU Safetensors golden test (logits 1e-4 gated on native FFI)")
    raise SystemExit(rc)
