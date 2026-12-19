"""NativeBackendPlugin(ExecutionBackend) backed by QwenMoERunner, TensorSource & GGUF Dequantizers.

Implements the ``atlas.interfaces.ExecutionBackend`` contract by:
- Loading unquantised floating-point weights (F32 / F16 / BF16) AND quantised
  GGUF tensors (Q4_0, Q4_1, Q8_0, Q2_K, Q3_K, Q4_K/Q4_K_M, Q5_0, Q5_1, Q5_K,
  Q6_K, IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS) from any ``TensorSource``
  (including ``GgufTensorSource``) through an explicit canonical-to-source name map.
- Refusing unknown/unsupported dtypes (or quantised tensors when
  ``profile={"allow_quantized": False}``) with a clear ``AtlasError``.
- Delegating ``forward(...)`` directly to ``QwenMoERunner.forward_token(...)``.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from atlas.interfaces import AtlasError, ExecutionBackend, TensorInfo, TensorSource
from atlas.moe.expert_ffn import SUPPORTED_TYPES as FFN_SUPPORTED_TYPES, dequantize_rows
from atlas.native.runtime.runner_qwen_moe import QwenMoEConfig, QwenMoERunner
from atlas.quant import ggml_types, i_quants

UNQUANTISED_DTYPES: Dict[str, str] = {
    "F32": "f32",
    "FP32": "f32",
    "FLOAT32": "f32",
    "F16": "f16",
    "FP16": "f16",
    "FLOAT16": "f16",
    "BF16": "bf16",
    "BFLOAT16": "bf16",
}

QUANT_DTYPE_ALIASES: Dict[str, str] = {
    "Q4_K_M": "Q4_K",
    "Q4_K_S": "Q4_K",
    "Q5_K_M": "Q5_K",
    "Q5_K_S": "Q5_K",
    "Q3_K_M": "Q3_K",
    "Q3_K_S": "Q3_K",
    "Q3_K_L": "Q3_K",
    "Q2_K_S": "Q2_K",
}

I_QUANT_DECODERS = {
    "IQ4_XS": i_quants.dequantize_iq4_xs,
    "IQ4_NL": i_quants.dequantize_iq4_nl,
    "IQ3_S": i_quants.dequantize_iq3_s,
    "IQ3_XXS": i_quants.dequantize_iq3_xxs,
    "IQ2_S": i_quants.dequantize_iq2_s,
    "IQ2_XS": i_quants.dequantize_iq2_xs,
}

SUPPORTED_GGUF_DTYPES: Tuple[str, ...] = tuple(
    sorted(set(UNQUANTISED_DTYPES) | set(FFN_SUPPORTED_TYPES) | set(QUANT_DTYPE_ALIASES) | set(I_QUANT_DECODERS))
)


def expected_weight_shapes(cfg: QwenMoEConfig) -> Dict[str, Tuple[int, ...]]:
    """Return every canonical weight key and its expected shape for QwenMoERunner."""
    q_dim = cfg.num_heads * cfg.head_dim
    kv_dim = cfg.num_kv_heads * cfg.head_dim
    shapes: Dict[str, Tuple[int, ...]] = {
        "embed_tokens": (cfg.vocab_size, cfg.hidden_size),
        "norm": (cfg.hidden_size,),
        "lm_head": (cfg.vocab_size, cfg.hidden_size),
    }
    for i in range(cfg.num_layers):
        p = f"layers.{i}"
        shapes[f"{p}.input_layernorm"] = (cfg.hidden_size,)
        shapes[f"{p}.post_attention_layernorm"] = (cfg.hidden_size,)
        shapes[f"{p}.q_proj"] = (q_dim, cfg.hidden_size)
        shapes[f"{p}.k_proj"] = (kv_dim, cfg.hidden_size)
        shapes[f"{p}.v_proj"] = (kv_dim, cfg.hidden_size)
        shapes[f"{p}.o_proj"] = (cfg.hidden_size, q_dim)
        shapes[f"{p}.gate"] = (cfg.num_experts, cfg.hidden_size)
        for e in range(cfg.num_experts):
            ep = f"{p}.experts.{e}"
            shapes[f"{ep}.gate_proj"] = (cfg.intermediate_size, cfg.hidden_size)
            shapes[f"{ep}.up_proj"] = (cfg.intermediate_size, cfg.hidden_size)
            shapes[f"{ep}.down_proj"] = (cfg.hidden_size, cfg.intermediate_size)
    return shapes


def build_default_name_map(cfg: QwenMoEConfig) -> Dict[str, Tuple[str, ...]]:
    """Explicit canonical-runner-key -> candidate TensorSource tensor names."""
    nmap: Dict[str, Tuple[str, ...]] = {
        "embed_tokens": ("embed_tokens", "model.embed_tokens.weight", "token_embd.weight"),
        "norm": ("norm", "model.norm.weight", "output_norm.weight"),
        "lm_head": ("lm_head", "lm_head.weight", "output.weight"),
    }
    for i in range(cfg.num_layers):
        p = f"layers.{i}"
        nmap[f"{p}.input_layernorm"] = (
            f"{p}.input_layernorm",
            f"model.layers.{i}.input_layernorm.weight",
            f"blk.{i}.attn_norm.weight",
        )
        nmap[f"{p}.post_attention_layernorm"] = (
            f"{p}.post_attention_layernorm",
            f"model.layers.{i}.post_attention_layernorm.weight",
            f"blk.{i}.ffn_norm.weight",
        )
        nmap[f"{p}.q_proj"] = (
            f"{p}.q_proj",
            f"model.layers.{i}.self_attn.q_proj.weight",
            f"blk.{i}.attn_q.weight",
        )
        nmap[f"{p}.k_proj"] = (
            f"{p}.k_proj",
            f"model.layers.{i}.self_attn.k_proj.weight",
            f"blk.{i}.attn_k.weight",
        )
        nmap[f"{p}.v_proj"] = (
            f"{p}.v_proj",
            f"model.layers.{i}.self_attn.v_proj.weight",
            f"blk.{i}.attn_v.weight",
        )
        nmap[f"{p}.o_proj"] = (
            f"{p}.o_proj",
            f"model.layers.{i}.self_attn.o_proj.weight",
            f"blk.{i}.attn_output.weight",
        )
        nmap[f"{p}.gate"] = (
            f"{p}.gate",
            f"model.layers.{i}.mlp.gate.weight",
            f"blk.{i}.ffn_gate_inp.weight",
        )
        for e in range(cfg.num_experts):
            ep = f"{p}.experts.{e}"
            nmap[f"{ep}.gate_proj"] = (
                f"{ep}.gate_proj",
                f"model.layers.{i}.mlp.experts.{e}.gate_proj.weight",
                f"blk.{i}.ffn_gate.{e}.weight",
            )
            nmap[f"{ep}.up_proj"] = (
                f"{ep}.up_proj",
                f"model.layers.{i}.mlp.experts.{e}.up_proj.weight",
                f"blk.{i}.ffn_up.{e}.weight",
            )
            nmap[f"{ep}.down_proj"] = (
                f"{ep}.down_proj",
                f"model.layers.{i}.mlp.experts.{e}.down_proj.weight",
                f"blk.{i}.ffn_down.{e}.weight",
            )
    return nmap


def _decode_tensor(
    info: TensorInfo,
    raw: memoryview,
    *,
    allow_quantized: bool = True,
) -> Tuple[np.ndarray, bool]:
    """Decode F32/F16/BF16 or supported GGML quantised tensor to float32.

    Returns ``(float32_array, was_quantized)``.
    """
    dtype_raw = str(info.dtype or "").strip().upper()
    kind = UNQUANTISED_DTYPES.get(dtype_raw)
    expected_elems = int(np.prod(info.shape)) if info.shape else 1

    if kind is not None:
        if kind == "f32":
            arr = np.frombuffer(raw, dtype=np.float32)
        elif kind == "f16":
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        else:
            u16 = np.frombuffer(raw, dtype=np.uint16)
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32)
        if arr.size != expected_elems:
            raise AtlasError(
                code="TENSOR_BYTE_SIZE_MISMATCH",
                subsystem="native_backend_plugin",
                message=(
                    f"Tensor {info.name!r} decoded {arr.size} elements, "
                    f"expected {expected_elems} for shape {info.shape}."
                ),
            )
        return np.array(arr.reshape(info.shape), dtype=np.float32, copy=True), False

    canonical_quant = QUANT_DTYPE_ALIASES.get(dtype_raw, dtype_raw)
    if canonical_quant in I_QUANT_DECODERS or canonical_quant in FFN_SUPPORTED_TYPES:
        if not allow_quantized:
            raise AtlasError(
                code="UNSUPPORTED_QUANTIZED_TENSOR",
                subsystem="native_backend_plugin",
                message=(
                    f"Refusing quantised GGUF tensor {info.name!r} with dtype {info.dtype!r}: "
                    "allow_quantized=False in profile."
                ),
            )
        raw_u8 = np.array(np.frombuffer(raw, dtype=np.uint8), copy=True)
        try:
            if canonical_quant in I_QUANT_DECODERS:
                decoded = I_QUANT_DECODERS[canonical_quant](raw_u8, expected_elems)
                out_shape = info.shape
            else:
                gtype = ggml_types.get_type(canonical_quant)
                if info.shape and len(info.shape) == 2:
                    if info.shape[1] % gtype.block_size == 0:
                        rows, cols = info.shape[0], info.shape[1]
                    elif info.shape[0] % gtype.block_size == 0:
                        # GGUF ne0-first shape (cols, rows) -> row-major (rows, cols)
                        cols, rows = info.shape[0], info.shape[1]
                    else:
                        rows, cols = info.shape[0], info.shape[1]
                    out_shape = (rows, cols)
                else:
                    cols = info.shape[-1] if info.shape else 1
                    rows = expected_elems // max(1, cols)
                    out_shape = info.shape
                decoded = dequantize_rows(raw_u8, gtype, cols, 0, rows)
        except Exception as exc:
            raise AtlasError(
                code="QUANT_DECODE_FAILED",
                subsystem="native_backend_plugin",
                message=f"Failed to dequantize tensor {info.name!r} ({info.dtype}): {exc}",
            ) from exc
        arr = np.asarray(decoded, dtype=np.float32)
        if arr.size != expected_elems:
            raise AtlasError(
                code="TENSOR_BYTE_SIZE_MISMATCH",
                subsystem="native_backend_plugin",
                message=(
                    f"Quantised tensor {info.name!r} decoded {arr.size} elements, "
                    f"expected {expected_elems} for shape {info.shape}."
                ),
            )
        return np.array(arr.reshape(out_shape), dtype=np.float32, copy=True), True

    raise AtlasError(
        code="UNSUPPORTED_TENSOR_DTYPE",
        subsystem="native_backend_plugin",
        message=f"Unsupported dtype {info.dtype!r} for tensor {info.name!r}.",
    )


def _config_from_profile(profile: Mapping[str, Any], metadata: Mapping[str, Any]) -> QwenMoEConfig:
    """Build QwenMoEConfig from profile overrides or TensorSource metadata."""
    if isinstance(profile.get("config"), QwenMoEConfig):
        return profile["config"]
    defaults = QwenMoEConfig()
    merged: Dict[str, Any] = {}
    for field_name in (
        "vocab_size",
        "hidden_size",
        "num_layers",
        "num_heads",
        "num_kv_heads",
        "head_dim",
        "intermediate_size",
        "num_experts",
        "num_experts_per_tok",
        "rms_norm_eps",
        "rope_theta",
    ):
        if field_name in profile:
            merged[field_name] = profile[field_name]
        elif field_name in metadata:
            merged[field_name] = metadata[field_name]
        else:
            merged[field_name] = getattr(defaults, field_name)
    return QwenMoEConfig(**merged)


@dataclass
class NativeModelHandle:
    """Live model handle returned by ``NativeBackendPlugin.load_model``."""

    handle_id: int
    runner: QwenMoERunner
    config: QwenMoEConfig
    source_format: str
    resolved_name_map: Dict[str, str]
    dequantized_tensor_count: int = 0
    quantized_dtypes_seen: Tuple[str, ...] = ()
    loaded_at: float = field(default_factory=time.time)
    unloaded: bool = False


class NativeBackendPlugin(ExecutionBackend):
    """ExecutionBackend delegating forward passes to ``QwenMoERunner`` with GGUF dequantization."""

    def __init__(self, name_map: Optional[Mapping[str, str | Sequence[str]]] = None) -> None:
        self._custom_name_map = dict(name_map) if name_map is not None else None
        self._lock = threading.Lock()
        self._handles: Dict[int, NativeModelHandle] = {}
        self._next_handle_id = 1

    def name(self) -> str:
        return "native_qwen_moe"

    def device_info(self) -> dict[str, Any]:
        return {
            "backend": self.name(),
            "runner": "QwenMoERunner",
            "device": "cpu",
            "supported_dtypes": list(SUPPORTED_GGUF_DTYPES),
            "quantized_gguf_supported": True,
        }

    def is_available(self) -> bool:
        return True

    def _resolve_name_map(
        self,
        cfg: QwenMoEConfig,
        profile: Mapping[str, Any],
    ) -> Dict[str, Tuple[str, ...]]:
        raw_map = profile.get("name_map", self._custom_name_map)
        if raw_map is None:
            return build_default_name_map(cfg)
        resolved: Dict[str, Tuple[str, ...]] = {}
        for canonical_key, target in raw_map.items():
            if isinstance(target, str):
                resolved[canonical_key] = (target,)
            else:
                resolved[canonical_key] = tuple(target)
        return resolved

    def load_model(self, source: TensorSource, profile: dict[str, Any]) -> NativeModelHandle:
        if not isinstance(source, TensorSource):
            raise AtlasError(
                code="INVALID_TENSOR_SOURCE",
                subsystem="native_backend_plugin",
                message=f"Expected TensorSource instance, got {type(source).__name__}",
            )
        profile = dict(profile or {})
        allow_quantized = bool(profile.get("allow_quantized", True))
        metadata = source.metadata() or {}
        cfg = _config_from_profile(profile, metadata)
        expected_shapes = expected_weight_shapes(cfg)
        name_map = self._resolve_name_map(cfg, profile)

        tensor_infos = source.list_tensors()
        by_name: Dict[str, TensorInfo] = {info.name: info for info in tensor_infos}

        weights: Dict[str, np.ndarray] = {}
        resolved_names: Dict[str, str] = {}
        dequant_count = 0
        quant_dtypes: Set[str] = set()

        for canonical_key, expected_shape in expected_shapes.items():
            candidates = name_map.get(canonical_key)
            if not candidates:
                raise AtlasError(
                    code="MISSING_NAME_MAP_ENTRY",
                    subsystem="native_backend_plugin",
                    message=f"No name_map entry defined for required runner weight {canonical_key!r}.",
                )
            matched_info: Optional[TensorInfo] = None
            for cand in candidates:
                if cand in by_name:
                    matched_info = by_name[cand]
                    break
            if matched_info is None:
                raise AtlasError(
                    code="MISSING_TENSOR",
                    subsystem="native_backend_plugin",
                    message=(
                        f"Required weight {canonical_key!r} not found in TensorSource; "
                        f"tried {list(candidates)}."
                    ),
                )

            raw_view = source.read_tensor_view(matched_info.name)
            try:
                arr, was_quant = _decode_tensor(matched_info, raw_view, allow_quantized=allow_quantized)
            finally:
                if isinstance(raw_view, memoryview):
                    raw_view.release()
            # Handle GGUF reversed ne0/ne1 storage if 2D matrix is stored transposed
            if tuple(arr.shape) != expected_shape and arr.ndim == 2 and tuple(arr.shape[::-1]) == expected_shape:
                arr = np.ascontiguousarray(arr.T)
            if tuple(arr.shape) != expected_shape:
                raise AtlasError(
                    code="TENSOR_SHAPE_MISMATCH",
                    subsystem="native_backend_plugin",
                    message=(
                        f"Weight {canonical_key!r} (from {matched_info.name!r}) has shape "
                        f"{tuple(arr.shape)}, expected {expected_shape}."
                    ),
                )
            if was_quant:
                dequant_count += 1
                quant_dtypes.add(str(matched_info.dtype).upper())
            weights[canonical_key] = arr
            resolved_names[canonical_key] = matched_info.name

        runner = QwenMoERunner(cfg, weights=weights)
        with self._lock:
            hid = self._next_handle_id
            self._next_handle_id += 1
            handle = NativeModelHandle(
                handle_id=hid,
                runner=runner,
                config=cfg,
                source_format=source.format_name(),
                resolved_name_map=resolved_names,
                dequantized_tensor_count=dequant_count,
                quantized_dtypes_seen=tuple(sorted(quant_dtypes)),
            )
            self._handles[hid] = handle
        return handle

    def _get_live_handle(self, handle: Any) -> NativeModelHandle:
        if not isinstance(handle, NativeModelHandle):
            raise AtlasError(
                code="INVALID_HANDLE",
                subsystem="native_backend_plugin",
                message=f"Expected NativeModelHandle, got {type(handle).__name__}",
            )
        with self._lock:
            stored = self._handles.get(handle.handle_id)
        if stored is None or stored.unloaded or handle.unloaded:
            raise AtlasError(
                code="HANDLE_UNLOADED",
                subsystem="native_backend_plugin",
                message=f"Model handle {handle.handle_id} is unloaded or unknown.",
            )
        return stored

    def unload_model(self, handle: Any) -> None:
        live = self._get_live_handle(handle)
        with self._lock:
            live.unloaded = True
            live.runner.weights.clear()
            live.runner.reset_cache()
            self._handles.pop(live.handle_id, None)

    def forward(
        self,
        handle: Any,
        token_ids: list[int],
        kv_cache: Any | None = None,
    ) -> np.ndarray:
        """Delegate forward pass to ``QwenMoERunner.forward_token``."""
        live = self._get_live_handle(handle)
        if not token_ids:
            raise AtlasError(
                code="EMPTY_TOKENS",
                subsystem="native_backend_plugin",
                message="token_ids must be a non-empty list of integers.",
            )

        runner = live.runner
        if kv_cache is None:
            runner.reset_cache()
            start_pos = 0
        else:
            runner.kv_cache = kv_cache
            start_pos = len(runner.kv_cache[0][0]) if runner.kv_cache else 0

        logits: Optional[np.ndarray] = None
        for offset, tid in enumerate(token_ids):
            logits = runner.forward_token(int(tid), start_pos + offset)
        assert logits is not None
        return logits
