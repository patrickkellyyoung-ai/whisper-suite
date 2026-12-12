"""GGUF architecture key normalizer (ATLAS-049).

Normalizes GGUF metadata keys (``llama.*`` / ``qwen2.*``) into the same canonical
``ArchConfig`` dict that is derived from a HuggingFace ``config.json``, so the
two sources can be compared key-for-key.  Re-exported from
``atlas.sources.gguf_source`` (the ticket's target file).

Nothing is invented: a canonical key whose source key is absent from the file is
simply left out of the result (and only the structural keys are required).
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

from atlas.errors import InvalidModelError, UnsupportedArchError

# Canonical ArchConfig keys, in stable order.
ARCH_CONFIG_KEYS = (
    "architecture",
    "vocab_size",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "intermediate_size",
    "max_position_embeddings",
    "rms_norm_eps",
    "rope_theta",
    "bos_token_id",
    "eos_token_id",
)

# Keys that must be present for a GGUF to be considered a usable architecture.
REQUIRED_KEYS = (
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "intermediate_size",
    "max_position_embeddings",
)

# canonical key -> suffix after "<arch>." in GGUF metadata
_GGUF_SUFFIX = {
    "hidden_size": "embedding_length",
    "num_hidden_layers": "block_count",
    "num_attention_heads": "attention.head_count",
    "num_key_value_heads": "attention.head_count_kv",
    "intermediate_size": "feed_forward_length",
    "max_position_embeddings": "context_length",
    "rms_norm_eps": "attention.layer_norm_rms_epsilon",
    "rope_theta": "rope.freq_base",
    "vocab_size": "vocab_size",
}

# Token-embedding tensor names: llama.cpp style first, then HF style.
EMBED_TENSOR_NAMES = ("token_embd.weight", "model.embed_tokens.weight")

# GGUF general.architecture / HF model_type -> canonical architecture name.
SUPPORTED_ARCHITECTURES = {"llama": "llama", "qwen2": "qwen2"}


def _canonical_arch(name: Any, source: str) -> str:
    key = str(name).strip().lower() if name is not None else ""
    if key not in SUPPORTED_ARCHITECTURES:
        raise UnsupportedArchError(cause=f"{source} architecture {name!r}; supported: {sorted(SUPPORTED_ARCHITECTURES)}")
    return SUPPORTED_ARCHITECTURES[key]


def _vocab_from_tensors(tensor_shapes: Mapping[str, Iterable[int]] | None, hidden: int | None) -> int | None:
    """Vocab size from the token-embedding tensor shape (the dim that is not hidden_size)."""
    if not tensor_shapes:
        return None
    name = next((n for n in EMBED_TENSOR_NAMES if n in tensor_shapes), None)
    if name is None:
        return None
    dims = [int(d) for d in tensor_shapes[name]]
    if len(dims) != 2:
        raise InvalidModelError(cause=f"{name} must be 2-D, got {dims}")
    if hidden is not None and hidden in dims:
        return dims[1] if dims[0] == hidden else dims[0]
    return max(dims)


def normalize_gguf_arch(metadata: Mapping[str, Any], tensor_shapes: Mapping[str, Iterable[int]] | None = None) -> dict[str, Any]:
    """Return the canonical ``ArchConfig`` dict for a GGUF ``metadata`` mapping."""
    arch = _canonical_arch(metadata.get("general.architecture"), "GGUF")
    out: dict[str, Any] = {"architecture": arch}
    for canon, suffix in _GGUF_SUFFIX.items():
        full = f"{arch}.{suffix}"
        if full in metadata and metadata[full] is not None:
            out[canon] = metadata[full]
    missing = [k for k in REQUIRED_KEYS if k not in out]
    if missing:
        raise InvalidModelError(cause="GGUF missing required keys: " + ", ".join(f"{arch}.{_GGUF_SUFFIX[k]}" for k in missing))
    # Grouped-query attention default: KV heads equal attention heads when not stated.
    out.setdefault("num_key_value_heads", out["num_attention_heads"])
    if "vocab_size" not in out:
        tokens = metadata.get("tokenizer.ggml.tokens")
        if isinstance(tokens, (list, tuple)) and tokens:
            out["vocab_size"] = len(tokens)
        else:
            vocab = _vocab_from_tensors(tensor_shapes, int(out["hidden_size"]))
            if vocab is not None:
                out["vocab_size"] = vocab
    for canon, key in (("bos_token_id", "tokenizer.ggml.bos_token_id"), ("eos_token_id", "tokenizer.ggml.eos_token_id")):
        if metadata.get(key) is not None:
            out[canon] = metadata[key]
    return _ordered(out)


def normalize_hf_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the canonical ``ArchConfig`` dict for a HuggingFace ``config.json`` mapping."""
    out: dict[str, Any] = {"architecture": _canonical_arch(config.get("model_type"), "config.json")}
    for canon in ARCH_CONFIG_KEYS[1:]:
        if config.get(canon) is not None:
            out[canon] = config[canon]
    missing = [k for k in REQUIRED_KEYS if k not in out]
    if missing:
        raise InvalidModelError(cause="config.json missing required keys: " + ", ".join(missing))
    out.setdefault("num_key_value_heads", out["num_attention_heads"])
    return _ordered(out)


def _ordered(d: Mapping[str, Any]) -> dict[str, Any]:
    return {k: d[k] for k in ARCH_CONFIG_KEYS if k in d}


def diff_arch_configs(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Keys present in BOTH configs whose values differ: ``{key: (a_value, b_value)}``."""
    return {k: (a[k], b[k]) for k in ARCH_CONFIG_KEYS if k in a and k in b and a[k] != b[k]}


def shared_keys(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    return [k for k in ARCH_CONFIG_KEYS if k in a and k in b]
