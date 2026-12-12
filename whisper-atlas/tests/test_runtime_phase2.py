"""ATLAS-423 acceptance: Phase2RuntimeManager loads + streams Safetensors and Q4_K GGUF.

pytest tests/test_runtime_phase2.py — registers golden fixtures in a temp
registry, loads them through Phase2RuntimeManager (UniversalTransformer
engine, packed GGUF quants), streams greedy chat tokens deterministically
for single-file safetensors, sharded safetensors and Q4_K GGUF, exercises
the cuda:0 placement path when available, embedded-GGUF tokenizer loading,
and unload/error paths.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

import torch  # noqa: E402

from atlas.api.runtime_phase2 import Phase2RuntimeManager, load_phase2_tokenizer  # noqa: E402
from fixture_helpers import golden_path  # noqa: E402
from test_gguf_spm import _gguf_with_tokenizer, _vocab  # noqa: E402

Q4K = ROOT / "fixtures" / "golden_llama_q4k" / "model_q4_k.gguf"
SHARDED = golden_path("sharded_safetensors")


@pytest.fixture()
def mgr(tmp_path):
    return Phase2RuntimeManager(db_path=tmp_path / "registry.db")


def _register(mgr, target, alias):
    rec = mgr.registry.register_model(str(target), alias=alias)
    return rec.alias or rec.model_id


def _stream(mgr, alias, max_tokens=4):
    return list(mgr.generate_chat_stream(
        alias, [{"role": "user", "content": "hi"}],
        max_tokens=max_tokens, temperature=0.0, top_p=1.0))


def test_safetensors_single_loads_and_streams_deterministically(mgr):
    alias = _register(mgr, golden_path("single_safetensors/model.safetensors"), "st-single")
    lm = mgr.load_model(alias, device="cpu")
    assert lm.dtype == "float32" and lm.model.__class__.__name__ == "UniversalStreamModel"
    first = _stream(mgr, alias)
    assert first, "no tokens streamed"
    assert mgr.unload_model(alias) is True
    lm2 = mgr.load_model(alias, device="cpu")  # reload from registry path
    second = _stream(mgr, alias)
    assert second == first  # greedy determinism across reload
    assert mgr.unload_model(alias) is True


def test_sharded_safetensors_loads_and_streams(mgr):
    alias = _register(mgr, SHARDED / "model.safetensors.index.json", "st-sharded")
    mgr.load_model(alias, device="cpu")
    out = _stream(mgr, alias)
    assert out
    assert mgr.unload_model(alias) is True


def test_q4k_gguf_loads_packed_and_streams(mgr):
    assert Q4K.is_file()
    alias = _register(mgr, Q4K, "q4k")
    lm = mgr.load_model(alias, device="cpu")
    assert lm.dtype == "packed"  # K-quant blocks stay packed in the engine
    out = _stream(mgr, alias)
    assert out
    assert mgr.unload_model(alias) is True
    # Reload + greedy determinism for the packed path too.
    mgr.load_model(alias, device="cpu")
    assert _stream(mgr, alias) == out
    assert mgr.unload_model(alias) is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_q4k_gguf_cuda_placement_streams(mgr):
    alias = _register(mgr, Q4K, "q4k-cuda")
    lm = mgr.load_model(alias, device="cuda:0")
    assert lm.device == "cuda:0"
    assert _stream(mgr, alias)
    assert mgr.unload_model(alias) is True


def test_embedded_gguf_tokenizer_loaded(tmp_path):
    tokens, scores, types = _vocab()
    path = _gguf_with_tokenizer(tmp_path / "spm.gguf", tokens, scores, types)
    with open(path, "ab") as fh:  # declared tensor payload (loader bounds-checks)
        fh.write(b"\x00" * 8192)
    tok = load_phase2_tokenizer(str(path))
    ids = tok.encode_text("hello world")
    assert ids and tok.decode_tokens(ids) == "hello world"
    assert tok.stop_ids()  # eos wired from header


def test_unknown_model_and_double_unload(mgr):
    with pytest.raises(KeyError):
        mgr.load_model("ghost", device="cpu")
    alias = _register(mgr, golden_path("single_safetensors/model.safetensors"), "st-x")
    mgr.load_model(alias, device="cpu")
    assert mgr.unload_model(alias) is True
    assert mgr.unload_model(alias) is False


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: Phase2RuntimeManager loads+streams Safetensors (single/sharded) and Q4_K GGUF")
        print("ATLAS-423 PASS: UniversalTransformer + GGUF tokenizer wired into AtlasRuntimeManager")
    raise SystemExit(rc)
