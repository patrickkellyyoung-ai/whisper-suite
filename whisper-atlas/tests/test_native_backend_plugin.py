"""Tests for NativeBackendPlugin(ExecutionBackend) with unquantised & quantised GGUF support."""
from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.interfaces import AtlasError, ExecutionBackend, TensorInfo, TensorSource
from atlas.native.cutover.native_backend_plugin import (
    NativeBackendPlugin,
    NativeModelHandle,
    build_default_name_map,
)
from atlas.native.runtime.runner_qwen_moe import QwenMoEConfig, QwenMoERunner
from atlas.quant import ggml_types
from atlas.sources.gguf_source import GgufTensorSource


class InMemoryTensorSource(TensorSource):
    """Minimal in-memory TensorSource for deterministic testing."""

    def __init__(
        self,
        tensors: Mapping[str, tuple[bytes, tuple[int, ...], str]],
        *,
        fmt: str = "safetensors",
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._fmt = fmt
        self._meta = dict(meta or {})
        self._raw: Dict[str, bytes] = {}
        self._infos: List[TensorInfo] = []
        offset = 0
        for name, (blob, shape, dtype) in tensors.items():
            self._raw[name] = blob
            self._infos.append(
                TensorInfo(
                    name=name,
                    shape=tuple(shape),
                    dtype=dtype,
                    offset=offset,
                    nbytes=len(blob),
                    shard_path="<memory>",
                )
            )
            offset += len(blob)

    def format_name(self) -> str:
        return self._fmt

    def metadata(self) -> dict[str, Any]:
        return dict(self._meta)

    def list_tensors(self) -> list[TensorInfo]:
        return list(self._infos)

    def read_tensor_view(self, name: str) -> memoryview:
        return memoryview(self._raw[name])

    def close(self) -> None:
        self._raw.clear()
        self._infos.clear()


def _small_cfg() -> QwenMoEConfig:
    return QwenMoEConfig(
        vocab_size=64,
        hidden_size=16,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=4,
        intermediate_size=32,
        num_experts=4,
        num_experts_per_tok=2,
    )


def _quant_cfg() -> QwenMoEConfig:
    # hidden_size=256 and intermediate_size=256 align cleanly with 256-element K-quant/IQ4_XS blocks
    return QwenMoEConfig(
        vocab_size=32,
        hidden_size=256,
        num_layers=1,
        num_heads=4,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=256,
        num_experts=2,
        num_experts_per_tok=1,
    )


def _weights_to_source(
    weights: Dict[str, np.ndarray],
    *,
    key_transform=lambda k: k,
    dtype_label: str = "F32",
    fmt: str = "safetensors",
) -> InMemoryTensorSource:
    payload: Dict[str, tuple[bytes, tuple[int, ...], str]] = {}
    for k, arr in weights.items():
        if dtype_label == "F32":
            blob = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        elif dtype_label == "F16":
            blob = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
        elif dtype_label == "BF16":
            u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
            blob = (u32 >> 16).astype(np.uint16).tobytes()
        else:
            blob = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        payload[key_transform(k)] = (blob, tuple(arr.shape), dtype_label)
    return InMemoryTensorSource(payload, fmt=fmt)


def _encode_q8_0(arr: np.ndarray) -> bytes:
    """Encode a 2D float32 array (cols % 32 == 0) into valid GGML Q8_0 blocks (34 B / 32 elems)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1, 32)
    out = bytearray()
    for blk in flat:
        amax = float(np.max(np.abs(blk)))
        scale = np.float16(amax / 127.0 if amax > 0 else 1.0)
        s_f = float(scale)
        q = np.clip(np.rint(blk / (s_f if s_f != 0 else 1.0)), -127, 127).astype(np.int8)
        out.extend(scale.tobytes())
        out.extend(q.tobytes())
    return bytes(out)


def _write_gguf_v3(path: Path, tensors: Dict[str, tuple[bytes, tuple[int, ...], int]]) -> None:
    """Write a minimal valid GGUF v3 file with GGUF ne0-first tensor shapes."""
    def gstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    meta = [gstr("general.architecture") + struct.pack("<I", 8) + gstr("qwen3moe")]
    infos = bytearray()
    blob = bytearray()
    for name, (raw, gguf_dims, qtype_id) in tensors.items():
        off = (len(blob) + 31) & ~31
        blob.extend(bytes(off - len(blob)))
        blob.extend(raw)
        infos.extend(gstr(name))
        infos.extend(struct.pack("<I", len(gguf_dims)))
        infos.extend(struct.pack("<" + "Q" * len(gguf_dims), *gguf_dims))
        infos.extend(struct.pack("<IQ", qtype_id, off))
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    prefix = header + b"".join(meta) + infos
    data_start = (len(prefix) + 31) & ~31
    path.write_bytes(prefix + bytes(data_start - len(prefix)) + blob)


def test_plugin_is_execution_backend():
    plugin = NativeBackendPlugin()
    assert isinstance(plugin, ExecutionBackend)
    assert plugin.is_available() is True
    assert plugin.name() == "native_qwen_moe"
    info = plugin.device_info()
    assert info["runner"] == "QwenMoERunner"
    assert info["quantized_gguf_supported"] is True
    assert "Q4_K_M" in info["supported_dtypes"]
    assert "Q8_0" in info["supported_dtypes"]
    assert "IQ4_XS" in info["supported_dtypes"]


def test_direct_runner_and_plugin_logits_match_exact():
    cfg = _small_cfg()
    direct_runner = QwenMoERunner(cfg, seed=123)
    source = _weights_to_source(direct_runner.weights, dtype_label="F32")

    plugin = NativeBackendPlugin()
    handle = plugin.load_model(source, {"config": cfg})
    assert isinstance(handle, NativeModelHandle)
    assert handle.dequantized_tensor_count == 0

    prompt = [3, 17, 42, 8, 63]
    direct_runner.reset_cache()
    expected_logits = None
    for pos, tid in enumerate(prompt):
        expected_logits = direct_runner.forward_token(tid, pos)

    plugin_logits = plugin.forward(handle, prompt)
    assert plugin_logits.shape == (cfg.vocab_size,)
    assert np.array_equal(plugin_logits, expected_logits)

    next_tok = int(np.argmax(expected_logits))
    expected_next = direct_runner.forward_token(next_tok, len(prompt))
    plugin_next = plugin.forward(handle, [next_tok], kv_cache=handle.runner.kv_cache)
    assert np.array_equal(plugin_next, expected_next)

    plugin.unload_model(handle)


def test_huggingface_and_gguf_unquantised_name_maps_match_runner():
    cfg = _small_cfg()
    direct_runner = QwenMoERunner(cfg, seed=77)
    default_map = build_default_name_map(cfg)
    prompt = [5, 11, 29]

    direct_runner.reset_cache()
    expected = None
    for pos, tid in enumerate(prompt):
        expected = direct_runner.forward_token(tid, pos)

    plugin = NativeBackendPlugin()

    hf_source = _weights_to_source(
        direct_runner.weights,
        key_transform=lambda k: default_map[k][1],
        fmt="safetensors",
    )
    h_hf = plugin.load_model(hf_source, {"config": cfg})
    assert np.array_equal(plugin.forward(h_hf, prompt), expected)
    plugin.unload_model(h_hf)

    gguf_source = _weights_to_source(
        direct_runner.weights,
        key_transform=lambda k: default_map[k][2],
        fmt="gguf",
    )
    h_gguf = plugin.load_model(gguf_source, {"config": cfg})
    assert np.array_equal(plugin.forward(h_gguf, prompt), expected)
    plugin.unload_model(h_gguf)


def test_explicit_custom_name_map_and_f16_bf16_decoding():
    cfg = _small_cfg()
    base_runner = QwenMoERunner(cfg, seed=99)
    custom_map = {k: f"custom_prefix::{k}" for k in base_runner.weights}
    prompt = [1, 2, 3, 4]

    for dtype_label in ("F16", "BF16"):
        source = _weights_to_source(
            base_runner.weights,
            key_transform=lambda k: custom_map[k],
            dtype_label=dtype_label,
        )
        plugin = NativeBackendPlugin()
        handle = plugin.load_model(source, {"config": cfg, "name_map": custom_map})
        plugin_logits = plugin.forward(handle, prompt)

        ref_runner = QwenMoERunner(cfg, weights={k: v.copy() for k, v in handle.runner.weights.items()})
        ref_logits = None
        for pos, tid in enumerate(prompt):
            ref_logits = ref_runner.forward_token(tid, pos)

        assert np.array_equal(plugin_logits, ref_logits)
        plugin.unload_model(handle)


@pytest.mark.parametrize("quant_dtype", ["Q4_0", "Q8_0", "Q4_K_M", "Q6_K", "IQ4_XS"])
def test_quantised_gguf_tensors_dequantize_and_match_runner(quant_dtype: str):
    cfg = _quant_cfg()
    base_runner = QwenMoERunner(cfg, seed=42)
    canon = "Q4_K" if quant_dtype == "Q4_K_M" else quant_dtype
    gtype = ggml_types.get_type(canon)

    rng = np.random.default_rng(101)
    tensors: Dict[str, tuple[bytes, tuple[int, ...], str]] = {}
    safe_scale = np.float16(0.05).tobytes()
    for k, arr in base_runner.weights.items():
        if arr.ndim == 2:
            n_blocks = arr.size // gtype.block_size
            raw_arr = rng.integers(0, 127, size=(n_blocks, gtype.type_size), dtype=np.uint8)
            # Ensure fp16 scale header bytes cannot randomly form NaN/Inf
            raw_arr[:, 0] = safe_scale[0]
            raw_arr[:, 1] = safe_scale[1]
            raw_arr[:, -2] = safe_scale[0]
            raw_arr[:, -1] = safe_scale[1]
            if gtype.type_size >= 4:
                raw_arr[:, 2] = safe_scale[0]
                raw_arr[:, 3] = safe_scale[1]
            tensors[k] = (raw_arr.tobytes(), tuple(arr.shape), quant_dtype)
        else:
            tensors[k] = (arr.astype(np.float32).tobytes(), tuple(arr.shape), "F32")

    source = InMemoryTensorSource(tensors, fmt="gguf")
    plugin = NativeBackendPlugin()
    handle = plugin.load_model(source, {"config": cfg})

    assert handle.dequantized_tensor_count > 0
    assert quant_dtype in handle.quantized_dtypes_seen

    prompt = [1, 5, 19]
    plugin_logits = plugin.forward(handle, prompt)
    assert plugin_logits.shape == (cfg.vocab_size,)
    assert np.all(np.isfinite(plugin_logits))

    # Compare against QwenMoERunner fed the exact dequantised float32 weights
    ref_runner = QwenMoERunner(cfg, weights={k: v.copy() for k, v in handle.runner.weights.items()})
    ref_logits = None
    for pos, tid in enumerate(prompt):
        ref_logits = ref_runner.forward_token(tid, pos)
    assert np.array_equal(plugin_logits, ref_logits)

    plugin.unload_model(handle)


def test_real_gguf_file_q8_0_loads_via_gguf_tensor_source(tmp_path: Path):
    cfg = _quant_cfg()
    base_runner = QwenMoERunner(cfg, seed=17)
    default_map = build_default_name_map(cfg)

    gguf_tensors: Dict[str, tuple[bytes, tuple[int, ...], int]] = {}
    for k, arr in base_runner.weights.items():
        gguf_name = default_map[k][2]
        if arr.ndim == 2:
            # GGUF dims are innermost-first (cols, rows); data is row-major [rows, cols]
            gguf_tensors[gguf_name] = (_encode_q8_0(arr), (arr.shape[1], arr.shape[0]), 8)
        else:
            gguf_tensors[gguf_name] = (arr.astype(np.float32).tobytes(), (arr.shape[0],), 0)

    gguf_path = tmp_path / "qwen_moe_q8_0.gguf"
    _write_gguf_v3(gguf_path, gguf_tensors)

    plugin = NativeBackendPlugin()
    with GgufTensorSource(gguf_path, packed_quants=True) as src:
        handle = plugin.load_model(src, {"config": cfg})
        assert handle.source_format == "gguf"
        assert handle.dequantized_tensor_count > 0
        assert "Q8_0" in handle.quantized_dtypes_seen

        logits = plugin.forward(handle, [2, 9, 14])
        assert logits.shape == (cfg.vocab_size,)
        assert np.all(np.isfinite(logits))
        plugin.unload_model(handle)


def test_refuses_quantized_when_disabled_and_unknown_dtypes():
    cfg = _small_cfg()
    base_runner = QwenMoERunner(cfg, seed=7)
    tensors = {}
    for idx, (k, arr) in enumerate(base_runner.weights.items()):
        dtype = "Q8_0" if idx == 0 else "F32"
        tensors[k] = (arr.tobytes(), tuple(arr.shape), dtype)

    plugin = NativeBackendPlugin()
    with pytest.raises(AtlasError) as exc_quant:
        plugin.load_model(InMemoryTensorSource(tensors, fmt="gguf"), {"config": cfg, "allow_quantized": False})
    assert exc_quant.value.code == "UNSUPPORTED_QUANTIZED_TENSOR"

    bad_tensors = {k: (arr.tobytes(), tuple(arr.shape), "BOGUS_QUANT" if k == "norm" else "F32") for k, arr in base_runner.weights.items()}
    with pytest.raises(AtlasError) as exc_unk:
        plugin.load_model(InMemoryTensorSource(bad_tensors, fmt="gguf"), {"config": cfg})
    assert exc_unk.value.code == "UNSUPPORTED_TENSOR_DTYPE"


def test_missing_tensor_shape_mismatch_and_lifecycle_errors():
    cfg = _small_cfg()
    base_runner = QwenMoERunner(cfg, seed=11)
    plugin = NativeBackendPlugin()

    partial = dict(base_runner.weights)
    del partial["lm_head"]
    with pytest.raises(AtlasError) as exc_missing:
        plugin.load_model(_weights_to_source(partial), {"config": cfg})
    assert exc_missing.value.code == "MISSING_TENSOR"

    bad_shape = dict(base_runner.weights)
    bad_shape["norm"] = np.ones(cfg.hidden_size + 1, dtype=np.float32)
    with pytest.raises(AtlasError) as exc_shape:
        plugin.load_model(_weights_to_source(bad_shape), {"config": cfg})
    assert exc_shape.value.code == "TENSOR_SHAPE_MISMATCH"

    handle = plugin.load_model(_weights_to_source(base_runner.weights), {"config": cfg})
    with pytest.raises(AtlasError) as exc_empty:
        plugin.forward(handle, [])
    assert exc_empty.value.code == "EMPTY_TOKENS"

    plugin.unload_model(handle)
    with pytest.raises(AtlasError) as exc_unloaded:
        plugin.forward(handle, [1])
    assert exc_unloaded.value.code == "HANDLE_UNLOADED"

    with pytest.raises(AtlasError) as exc_double:
        plugin.unload_model(handle)
    assert exc_double.value.code == "HANDLE_UNLOADED"
