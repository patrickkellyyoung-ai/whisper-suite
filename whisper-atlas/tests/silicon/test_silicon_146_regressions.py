"""SILICON-146: Cross-engine regression suite (v1.0 Safetensors + v2.0 Pure-Silicon GGUF).

The same logical weights take both engine paths:

* **v1.0 Safetensors** — saved/loaded via ``safetensors.torch``;
  round-trip must be bit-exact.
* **v2.0 GGUF** — quantized to Q8_0, encoded as canonical GGUF
  blocks (f16 scale + int8[32]), written as a real GGUF file,
  parsed back through the production ``GgufReaderV2``, converted
  with ``from_ggml_q8_0`` and dequantized. Errors must stay inside
  the Q8_0 per-superblock bound (scale/2 per element, widened by
  the f16 scale rounding the format imposes).

Cross-engine forward parity: a fixed input pushed through both
weight sets must differ by no more than the analytic quantization
bound ``sum_k |x_k| * scale(row, k//32) / 2`` (plus f16 slack), and
a torch-CUDA matmul leg (when available) agrees with the CPU path
on the GGUF weights. Corrupt files (bad magic, truncation) must be
rejected by the reader, not crash it.
"""
from __future__ import annotations

import re
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file  # noqa: E402

from atlas.silicon.gguf_reader_v2 import GgufParseError, GgufReaderV2  # noqa: E402
from atlas.silicon.wgpu.quant_linear import (  # noqa: E402
    dequantize_weight_q8, from_ggml_q8_0, quantize_weight_q8,
)

F32_TYPE = 0
Q8_0_TYPE = 8
ALIGNMENT = 32


def _weights():
    rng = np.random.default_rng(146)
    return {
        "embed_tokens.weight": (rng.standard_normal((24, 96)) * 0.4).astype(np.float32),
        "ffn_gate.weight": (rng.standard_normal((48, 96)) * 0.2).astype(np.float32),
        "norm.weight": (rng.random(96) + 0.5).astype(np.float32),
    }


def _ggml_name(name: str) -> str:
    return name


def _encode_gguf_q8_0(weights: np.ndarray) -> bytes:
    """f32 [rows, cols] -> canonical GGUF Q8_0 block bytes (34B/block)."""
    qpool, scales = quantize_weight_q8(weights)
    rows, cols = weights.shape
    from atlas.silicon.wgpu.quant_linear import dequantize_weight_q8 as deq
    deq_w = deq(qpool, scales, cols)
    out = bytearray()
    for r in range(rows):
        for sb in range(cols // 32):
            out += struct.pack("<e", np.float32(scales[r, sb]))
            block = deq_w[r, sb * 32:(sb + 1) * 32]
            scale = float(scales[r, sb])
            qvals = (np.clip(np.rint(block / scale), -127, 127).astype(np.int8)
                     if scale > 0 else np.zeros(32, np.int8))
            out += qvals.tobytes()
    return bytes(out)


def _write_gguf(path: Path, tensors: dict) -> None:
    """Minimal GGUF v3 writer: tensors = {name: (ggml_dims, type_id, bytes)}."""
    items = sorted(tensors.items())
    body = bytearray()
    body += struct.pack("<I", 3)                      # version
    body += struct.pack("<Q", len(items))             # tensor_count
    body += struct.pack("<Q", 0)                      # kv_count
    offsets = {}
    cursor = 0
    for name, (dims, _tid, data) in items:
        encoded = name.encode("utf-8")
        body += struct.pack("<Q", len(encoded)) + encoded
        body += struct.pack("<I", len(dims))
        for d in dims:
            body += struct.pack("<Q", int(d))
        body += struct.pack("<I", _tid)
        body += struct.pack("<Q", cursor)
        offsets[name] = cursor
        cursor += len(data) + (-len(data) % ALIGNMENT)
    # Pad header to alignment, then tensor payloads at recorded offsets.
    header_len = 4 + len(body)  # +4 for the GGUF magic
    pad = (-header_len) % ALIGNMENT
    payload = bytearray(b"GGUF" + bytes(body) + b"\x00" * (pad + cursor))
    for name, (_dims, _tid, data) in items:
        start = header_len + pad + offsets[name]
        payload[start:start + len(data)] = data
    path.write_bytes(bytes(payload))


def _build_engines(tmp_path: Path):
    weights = _weights()
    # v1.0: safetensors (exact).
    st_path = tmp_path / "model.safetensors"
    save_file({k: torch.from_numpy(v) for k, v in weights.items()}, str(st_path))
    st_loaded = {k: v.numpy() for k, v in load_file(str(st_path)).items()}

    # v2.0: GGUF with Q8_0 for 2-D weights, F32 for the norm vector.
    gguf_tensors = {}
    for name, w in weights.items():
        if w.ndim == 2:
            gguf_tensors[name] = ((w.shape[1], w.shape[0]), Q8_0_TYPE,
                                  _encode_gguf_q8_0(w))
        else:
            gguf_tensors[name] = ((w.shape[0],), F32_TYPE, w.tobytes())
    gguf_path = tmp_path / "model.gguf"
    _write_gguf(gguf_path, gguf_tensors)
    return weights, st_loaded, gguf_path


def test_safetensors_roundtrip_is_bit_exact(tmp_path):
    weights, loaded, _gguf = _build_engines(tmp_path)
    for name, original in weights.items():
        assert np.array_equal(loaded[name], original), name


def test_gguf_parse_and_dequant_within_q8_bound(tmp_path):
    weights, _st, gguf_path = _build_engines(tmp_path)
    reader = GgufReaderV2(gguf_path)
    try:
        parsed = reader.parse()
        assert set(reader.tensor_names()) == set(weights)
        for name in ("embed_tokens.weight", "ffn_gate.weight"):
            info = reader.get_tensor(name)
            assert info.type_name == "Q8_0", (name, info)
            rows, cols = weights[name].shape
            assert info.dims == (cols, rows)  # GGUF stores dims reversed
            qpool, scales = from_ggml_q8_0(reader.tensor_bytes(name), rows, cols)
            deq = dequantize_weight_q8(qpool, scales, cols)
            err = np.abs(deq - weights[name])
            bound = np.repeat(scales / 2, 32, axis=1) + 1e-3 + np.abs(scales).repeat(32, axis=1) * 0.01
            assert bool(np.all(err <= bound + 1e-6)), (name, float(err.max()))
        # F32 norm tensor round-trips exactly through GGUF bytes.
        norm_info = reader.get_tensor("norm.weight")
        assert norm_info.type_name == "F32"
        norm_back = np.frombuffer(reader.tensor_bytes("norm.weight"),
                                  dtype=np.float32).copy()
        assert np.array_equal(norm_back, weights["norm.weight"])
        assert parsed.alignment == ALIGNMENT
    finally:
        reader.close()


def test_cross_engine_forward_parity(tmp_path):
    weights, st_loaded, gguf_path = _build_engines(tmp_path)
    x = np.random.default_rng(1).standard_normal((4, 96)).astype(np.float32)

    # v1 outputs from safetensors weights (exact originals).
    y_v1 = {}
    for name in ("embed_tokens.weight", "ffn_gate.weight"):
        y_v1[name] = x.astype(np.float64) @ st_loaded[name].astype(np.float64).T

    reader = GgufReaderV2(gguf_path)
    try:
        for name in ("embed_tokens.weight", "ffn_gate.weight"):
            rows, cols = weights[name].shape
            qpool, scales = from_ggml_q8_0(reader.tensor_bytes(name), rows, cols)
            deq = dequantize_weight_q8(qpool, scales, cols)
            y_v2 = x.astype(np.float64) @ deq.astype(np.float64).T
            # Analytic bound: sum_k |x_k| * (scale_k/2 + f16 slack), per output.
            slack = (np.abs(scales).repeat(32, axis=1) * 0.01 + 1e-3)
            per_elem = np.repeat(scales, 32, axis=1) / 2 + slack  # [rows, k]
            bound = np.abs(x).astype(np.float64) @ per_elem.T
            diff = np.abs(y_v2 - y_v1[name])
            assert bool(np.all(diff <= bound + 1e-9)), \
                (name, float(diff.max()), float(bound.max()))
    finally:
        reader.close()


def test_cuda_matmul_leg_matches_cpu(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device on this host")
    _weights_map, _st, gguf_path = _build_engines(tmp_path)
    reader = GgufReaderV2(gguf_path)
    try:
        rows, cols = 24, 96
        qpool, scales = from_ggml_q8_0(
            reader.tensor_bytes("embed_tokens.weight"), rows, cols)
        deq = dequantize_weight_q8(qpool, scales, cols)
    finally:
        reader.close()
    x = np.random.default_rng(2).standard_normal((4, 96)).astype(np.float32)
    cpu = x.astype(np.float64) @ deq.astype(np.float64).T
    gpu = (torch.from_numpy(x).to("cuda:0")
           @ torch.from_numpy(deq).to("cuda:0").T).cpu().numpy()
    assert float(np.max(np.abs(gpu - cpu))) < 1e-3


def test_corrupt_gguf_rejected(tmp_path):
    _w, _st, gguf_path = _build_engines(tmp_path)
    data = gguf_path.read_bytes()
    bad_magic = tmp_path / "bad.gguf"
    bad_magic.write_bytes(b"XXXX" + data[4:])
    with pytest.raises(GgufParseError):
        GgufReaderV2(bad_magic).tensor_names()
    truncated = tmp_path / "trunc.gguf"
    truncated.write_bytes(data[: max(8, len(data) // 3)])
    with pytest.raises(GgufParseError):
        GgufReaderV2(truncated).tensor_names()


def test_no_llama_usage_in_engines():
    usage = re.compile(r"llama_cpp|llama-server|llama_server|import\s+llama|"
                       r"from\s+llama|ctypes.*llama|subprocess.*llama", re.I)
    for rel in ("atlas/silicon/gguf_reader_v2.py", "atlas/silicon/wgpu/quant_linear.py"):
        lines = (ROOT / rel).read_text(encoding="utf-8").splitlines()
        code = [l for l in lines if not l.strip().startswith("#")
                and not l.strip().startswith('"""')]
        assert not [l for l in code if usage.search(l)], rel


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-146 PASS: safetensors exact, GGUF Q8 within bound, forward parity holds")
    raise SystemExit(rc)
