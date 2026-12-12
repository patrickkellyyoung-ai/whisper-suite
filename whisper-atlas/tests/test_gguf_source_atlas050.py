# ATLAS-050: GGUF Q8_0 / I8 scale extraction & dequantization tests.
#
# Acceptance: dequantized model_q8_0.gguf weights match the F32 fixture
# within max_abs < 0.02, using scales extracted from atlas.q8_scales_json
# (plus synthetic Q8_0 block-format and missing-scale error cases).
#
# Run: python tests/test_gguf_source_atlas050.py
from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

FIXTURE = ROOT / "fixtures" / "golden_llama_tiny"
Q8_FILE = FIXTURE / "model_q8_0.gguf"
F32_FILE = FIXTURE / "model_f32.gguf"


def _gguf_string(s: str) -> bytes:
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def _synthetic_gguf(path: Path, tensors, extra_kvs=()) -> None:
    """Minimal GGUF v3: tensors = [(name, shape_tuple, ggml_type, data)].

    `shape_tuple` is written to the file in GGUF order (as the source
    parser reads it back), so expectations use the same order.
    """
    kvs = [("general.architecture", 8, _gguf_string("llama")),
           ("general.alignment", 4, struct.pack("<I", 32))]
    kvs.extend(extra_kvs)
    out = bytearray()
    out += b"GGUF" + struct.pack("<I", 3)
    out += struct.pack("<QQ", len(tensors), len(kvs))
    for key, vtype, payload in kvs:
        out += _gguf_string(key) + struct.pack("<I", vtype) + payload
    offset = 0
    chunks = []
    for name, shape, gtype, data in tensors:
        out += _gguf_string(name)
        out += struct.pack("<I", len(shape))
        for dim in shape:
            out += struct.pack("<Q", dim)
        out += struct.pack("<I", gtype) + struct.pack("<Q", offset)
        pad = (32 - (len(data) % 32)) % 32
        chunks.append(data + b"\x00" * pad)
        offset += len(data) + pad
    out += b"\x00" * ((32 - (len(out) % 32)) % 32)
    out += b"".join(chunks)
    path.write_bytes(bytes(out))


# --------------------------------------------------------------------------
def test_scale_extraction_from_q8_scales_json():
    with GgufTensorSource(Q8_FILE) as src:
        scales = src.q8_scales()
        infos = {i.name: i for i in src.list_tensors()}
        i8_names = {n for n, i in infos.items() if i.dtype == "I8"}
        assert i8_names, "fixture should carry I8 tensors"
        assert set(scales) == i8_names, (set(scales) ^ i8_names)
        assert all(isinstance(v, float) and v > 0 for v in scales.values())
        for name in i8_names:
            assert src.tensor_scale(name) == scales[name]
            desc = src.quantization_descriptor(name)
            assert desc["dtype"] == "I8" and desc["ggml_type"] == 24
            assert desc["block_size"] == 1 and desc["per_tensor_scale"] == scales[name]

        # F32 tensors carry no per-tensor scale; asking raises explicitly.
        f32_names = [n for n, i in infos.items() if i.dtype == "F32"]
        if f32_names:
            try:
                src.tensor_scale(f32_names[0])
            except KeyError as exc:
                assert "no scale" in str(exc)
            else:
                raise AssertionError("missing scale did not raise")


# --------------------------------------------------------------------------
def test_dequantized_q8_matches_f32_within_acceptance():
    with GgufTensorSource(Q8_FILE) as qsrc, GgufTensorSource(F32_FILE) as fsrc:
        qnames = {i.name for i in qsrc.list_tensors()}
        fnames = {i.name for i in fsrc.list_tensors()}
        assert qnames == fnames and len(qnames) == 21

        worst = 0.0
        for name in sorted(qnames):
            q = qsrc.dequantize_tensor(name)
            f = fsrc.dequantize_tensor(name)
            assert q.dtype == np.float32 and f.dtype == np.float32
            assert q.shape == f.shape, (name, q.shape, f.shape)
            diff = float(np.abs(q - f).max()) if q.size else 0.0
            worst = max(worst, diff)
            assert diff < 0.02, f"{name}: max_abs {diff} >= 0.02"
        assert worst > 0.0, "quantized weights must actually differ (not a copy)"
        print(f"  worst per-tensor max_abs diff: {worst:.6f} (< 0.02 across {len(qnames)} tensors)")

        all_q = qsrc.dequantize_all()
        assert set(all_q) == qnames


# --------------------------------------------------------------------------
def test_synthetic_q8_0_block_format():
    # One Q8_0 block: f16 scale 0.5 + int8 pattern [4, -8, 0..., 127]
    block = struct.pack("<e", 0.5) + bytes([4] * 8 + [(-8) & 0xFF] * 8 + [0] * 15 + [127])
    assert len(block) == 34
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "q8block.gguf"
        _synthetic_gguf(path, [("w", (32,), 8, block)])
        with GgufTensorSource(path) as src:
            arr = src.dequantize_tensor("w")
            assert arr.shape == (32,)
            assert arr[0] == 2.0 and arr[8] == -4.0 and arr[31] == 63.5
            assert src.quantization_descriptor("w")["block_bytes"] == 34


# --------------------------------------------------------------------------
def test_missing_scale_for_i8_is_explicit_error():
    raw = struct.pack("<32b", *([3] * 32))
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "noscale.gguf"
        _synthetic_gguf(path, [("w", (32,), 24, raw)])  # no atlas.q8_scales_json KV
        with GgufTensorSource(path) as src:
            assert src.q8_scales() == {}
            try:
                src.dequantize_tensor("w")
            except KeyError as exc:
                assert "no scale" in str(exc)
            else:
                raise AssertionError("I8 dequantize without scale did not raise")


test_scale_extraction_from_q8_scales_json()
test_dequantized_q8_matches_f32_within_acceptance()
test_synthetic_q8_0_block_format()
test_missing_scale_for_i8_is_explicit_error()

print("ATLAS-050 PASS: Q8/I8 scales extracted from atlas.q8_scales_json; dequantized model_q8_0 matches F32 max_abs < 0.02")
print("ATLAS050_GGUF_Q8_SCALES_OK")
