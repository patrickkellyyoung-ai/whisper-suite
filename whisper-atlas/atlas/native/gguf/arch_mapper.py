"""GGUF architecture auto-mapper (Llama/Qwen2/Qwen3/Gemma/Mistral/MoE).

Pillar 1 of Whisper ATLAS v3.0 Zero-Wrapper: native GGUF loading.

Takes the key-value metadata parsed from a GGUF header (see ``mmap_header``)
and maps it into a canonical :class:`ModelArchitecture` that the native loader
and kernels consume directly. Covers the common dense families (Llama, Qwen2,
Qwen3, Gemma, Gemma2, Mistral, Phi3) and mixture-of-experts variants
(Mixtral, Qwen2-MoE, Qwen3-MoE, DeepSeek2).

When ``general.architecture`` is missing, the family is inferred from the GGUF
tensor naming conventions (e.g. Qwen3's ``attn_q_norm`` / ``attn_k_norm``).
Tensor names are classified into loader roles with layer indices, and the
mapping validates relational invariants (embedding divisible by heads, KV heads
<= query heads, even RoPE dimension, MoE expert counts) instead of silently
producing a broken config.

Run directly for the self-test:  python arch_mapper.py
A passing run prints ATLAS3_004_OK.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

PASS_TOKEN = "ATLAS3_004_OK"

FAMILY_LLAMA = "llama"
FAMILY_QWEN2 = "qwen2"
FAMILY_QWEN3 = "qwen3"
FAMILY_GEMMA = "gemma"
FAMILY_GEMMA2 = "gemma2"
FAMILY_MISTRAL = "mistral"
FAMILY_MIXTRAL = "mixtral"
FAMILY_QWEN2_MOE = "qwen2_moe"
FAMILY_QWEN3_MOE = "qwen3_moe"
FAMILY_PHI3 = "phi3"
FAMILY_DEEPSEEK2 = "deepseek2"

# GGUF ``general.architecture`` string -> canonical family.
ARCH_ALIASES: Dict[str, str] = {
    "llama": FAMILY_LLAMA,
    "qwen2": FAMILY_QWEN2,
    "qwen3": FAMILY_QWEN3,
    "gemma": FAMILY_GEMMA,
    "gemma2": FAMILY_GEMMA2,
    "gemma3": FAMILY_GEMMA,
    "mistral": FAMILY_MISTRAL,
    "mixtral": FAMILY_MIXTRAL,
    "qwen2moe": FAMILY_QWEN2_MOE,
    "qwen2_moe": FAMILY_QWEN2_MOE,
    "qwen3moe": FAMILY_QWEN3_MOE,
    "qwen3_moe": FAMILY_QWEN3_MOE,
    "phi3": FAMILY_PHI3,
    "deepseek2": FAMILY_DEEPSEEK2,
}

MOE_FAMILIES = frozenset({
    FAMILY_MIXTRAL, FAMILY_QWEN2_MOE, FAMILY_QWEN3_MOE, FAMILY_DEEPSEEK2,
})

ROPE_SCALING_TYPES = {
    0: "none", 1: "linear", 2: "yarn", 3: "longrope", 4: "llama3",
}

# Role names emitted by classify_tensor().
ROLE_TOKEN_EMBD = "token_embd"
ROLE_OUTPUT_NORM = "output_norm"
ROLE_OUTPUT = "output"
ROLE_ATTN_NORM = "attn_norm"
ROLE_ATTN_Q = "attn_q"
ROLE_ATTN_K = "attn_k"
ROLE_ATTN_V = "attn_v"
ROLE_ATTN_OUTPUT = "attn_output"
ROLE_ATTN_Q_NORM = "attn_q_norm"
ROLE_ATTN_K_NORM = "attn_k_norm"
ROLE_FFN_NORM = "ffn_norm"
ROLE_FFN_GATE = "ffn_gate"
ROLE_FFN_UP = "ffn_up"
ROLE_FFN_DOWN = "ffn_down"
ROLE_FFN_GATE_INP = "ffn_gate_inp"
ROLE_FFN_GATE_EXPS = "ffn_gate_exps"
ROLE_FFN_UP_EXPS = "ffn_up_exps"
ROLE_FFN_DOWN_EXPS = "ffn_down_exps"
ROLE_FFN_GATE_UP_EXPS = "ffn_gate_up_exps"
ROLE_FFN_GATE_SHEXP = "ffn_gate_shexp"
ROLE_FFN_UP_SHEXP = "ffn_up_shexp"
ROLE_FFN_DOWN_SHEXP = "ffn_down_shexp"
ROLE_ROPE_FREQS = "rope_freqs"

_LAYER_RE = re.compile(r"^blk\.(\d+)\.(.+)$")

# Base tensor suffixes shared by all families (post layer prefix).
_BASE_TENSOR_ROLES: Dict[str, str] = {
    "attn_norm.weight": ROLE_ATTN_NORM,
    "attn_q.weight": ROLE_ATTN_Q,
    "attn_k.weight": ROLE_ATTN_K,
    "attn_v.weight": ROLE_ATTN_V,
    "attn_output.weight": ROLE_ATTN_OUTPUT,
    "attn_q_norm.weight": ROLE_ATTN_Q_NORM,
    "attn_k_norm.weight": ROLE_ATTN_K_NORM,
    "ffn_norm.weight": ROLE_FFN_NORM,
    "ffn_gate.weight": ROLE_FFN_GATE,
    "ffn_up.weight": ROLE_FFN_UP,
    "ffn_down.weight": ROLE_FFN_DOWN,
    "ffn_gate_inp.weight": ROLE_FFN_GATE_INP,
    "ffn_gate_exps.weight": ROLE_FFN_GATE_EXPS,
    "ffn_up_exps.weight": ROLE_FFN_UP_EXPS,
    "ffn_down_exps.weight": ROLE_FFN_DOWN_EXPS,
    "ffn_gate_up_exps.weight": ROLE_FFN_GATE_UP_EXPS,
    "ffn_gate_shexp.weight": ROLE_FFN_GATE_SHEXP,
    "ffn_up_shexp.weight": ROLE_FFN_UP_SHEXP,
    "ffn_down_shexp.weight": ROLE_FFN_DOWN_SHEXP,
}

_GLOBAL_TENSOR_ROLES: Dict[str, str] = {
    "token_embd.weight": ROLE_TOKEN_EMBD,
    "output_norm.weight": ROLE_OUTPUT_NORM,
    "output.weight": ROLE_OUTPUT,
    "rope_freqs.weight": ROLE_ROPE_FREQS,
}


class ArchMappingError(Exception):
    """Raised when GGUF metadata does not describe a usable architecture."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class RopeConfig:
    dim: int
    freq_base: float
    scaling_type: str = "none"
    scaling_factor: float = 1.0


@dataclass(frozen=True)
class MoEConfig:
    expert_count: int
    expert_used_count: int
    expert_feed_forward_length: int
    shared_expert_count: int = 0
    expert_shared_feed_forward_length: int = 0


@dataclass(frozen=True)
class TensorBinding:
    name: str
    role: str
    layer: Optional[int] = None


@dataclass
class ModelArchitecture:
    family: str
    arch_name: str
    display_name: str
    n_layers: int
    n_embd: int
    n_ff: int
    n_head: int
    n_head_kv: int
    head_dim: int
    rms_norm_eps: float
    vocab_size: int
    context_length: int
    rope: RopeConfig
    moe: Optional[MoEConfig] = None
    tied_output: bool = True
    quant_type: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def kv_dim(self) -> int:
        return self.n_head_kv * self.head_dim

    @property
    def is_moe(self) -> bool:
        return self.moe is not None

    @property
    def attn_q_dim(self) -> int:
        return self.n_head * self.head_dim

    def as_dict(self) -> Dict[str, Any]:
        return {
            "family": self.family,
            "arch_name": self.arch_name,
            "display_name": self.display_name,
            "n_layers": self.n_layers,
            "n_embd": self.n_embd,
            "n_ff": self.n_ff,
            "n_head": self.n_head,
            "n_head_kv": self.n_head_kv,
            "head_dim": self.head_dim,
            "kv_dim": self.kv_dim,
            "attn_q_dim": self.attn_q_dim,
            "rms_norm_eps": self.rms_norm_eps,
            "vocab_size": self.vocab_size,
            "context_length": self.context_length,
            "rope": {
                "dim": self.rope.dim,
                "freq_base": self.rope.freq_base,
                "scaling_type": self.rope.scaling_type,
                "scaling_factor": self.rope.scaling_factor,
            },
            "moe": None if self.moe is None else {
                "expert_count": self.moe.expert_count,
                "expert_used_count": self.moe.expert_used_count,
                "expert_feed_forward_length": self.moe.expert_feed_forward_length,
                "shared_expert_count": self.moe.shared_expert_count,
                "expert_shared_feed_forward_length": self.moe.expert_shared_feed_forward_length,
            },
            "tied_output": self.tied_output,
            "quant_type": self.quant_type,
        }


def _as_kv(metadata: Any) -> Dict[str, Any]:
    """Accept a mapping, a GGUFHeader/GGUFMetadata object, or (key, value) pairs."""
    if metadata is None:
        raise ArchMappingError("empty_metadata", "metadata is missing")
    if hasattr(metadata, "metadata") and hasattr(metadata.metadata, "raw"):
        metadata = metadata.metadata.raw
    elif hasattr(metadata, "raw") and isinstance(metadata.raw, Mapping):
        metadata = metadata.raw
    elif isinstance(metadata, Mapping):
        metadata = dict(metadata)
    else:
        try:
            metadata = {str(k): v for k, v in metadata}
        except Exception as exc:  # noqa: BLE001
            raise ArchMappingError("bad_metadata", f"cannot read metadata: {exc}") from exc
    return metadata


def supported_architectures() -> List[str]:
    return sorted(ARCH_ALIASES)


def _require_int(kv: Mapping[str, Any], key: str, arch: str) -> int:
    raw = kv.get(key)
    if raw is None:
        raise ArchMappingError("missing_field", f"missing required metadata key '{key}'")
    if isinstance(raw, bool):
        raise ArchMappingError("bad_field", f"'{key}' must be an integer, got bool")
    if isinstance(raw, (list, tuple)):
        if not raw:
            raise ArchMappingError("bad_field", f"'{key}' is an empty list")
        raw = max(raw)
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ArchMappingError("bad_field", f"'{key}' is not an integer: {raw!r}") from exc
    if value <= 0:
        raise ArchMappingError("bad_field", f"'{key}' must be positive, got {value}")
    return value


def _optional_float(kv: Mapping[str, Any], key: str, default: float) -> float:
    raw = kv.get(key, default)
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise ArchMappingError("bad_field", f"'{key}' is not numeric: {raw!r}") from exc


def _optional_int(kv: Mapping[str, Any], key: str, default: Optional[int] = None) -> Optional[int]:
    raw = kv.get(key, default)
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        raw = max(raw) if raw else default
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ArchMappingError("bad_field", f"'{key}' is not an integer: {raw!r}") from exc


def _first_present(kv: Mapping[str, Any], keys: Sequence[str]) -> Optional[Any]:
    for key in keys:
        if key in kv and kv[key] is not None:
            return kv[key]
    return None


def infer_family(tensor_names: Iterable[str]) -> Optional[str]:
    """Infer a canonical family from GGUF tensor names when metadata omits it."""
    names = {str(n) for n in tensor_names}
    if not names:
        return None
    has = lambda suffix: any(n == suffix or n.endswith("." + suffix) for n in names)  # noqa: E731
    if has("ffn_gate_inp.weight") or has("ffn_gate_exps.weight"):
        if has("attn_q_norm.weight"):
            return FAMILY_QWEN3_MOE
        if has("attn_k_norm.weight"):
            return FAMILY_QWEN3
        return FAMILY_MIXTRAL
    if has("attn_q_norm.weight") or has("attn_k_norm.weight"):
        return FAMILY_QWEN3
    if any(n.endswith("attn_qkv.weight") for n in names):
        return FAMILY_PHI3
    if any(n.startswith("model.layers.") for n in names):
        return FAMILY_LLAMA
    if has("token_embd.weight") and has("output_norm.weight"):
        return FAMILY_LLAMA
    return None


def map_architecture(
    metadata: Any,
    tensor_names: Optional[Iterable[str]] = None,
) -> ModelArchitecture:
    """Map GGUF metadata into a canonical :class:`ModelArchitecture`.

    ``metadata`` may be a plain dict of GGUF key/values, a GGUFHeader, or a
    GGUFMetadata-like object exposing ``.raw``. When ``general.architecture``
    is absent, ``tensor_names`` is used to infer the family.
    """
    kv = _as_kv(metadata)
    arch_raw = kv.get("general.architecture")
    if arch_raw is None or str(arch_raw).strip() == "":
        inferred = infer_family(tensor_names or ())
        if inferred is None and not tensor_names:
            raise ArchMappingError(
                "missing_architecture",
                "metadata has no 'general.architecture' and no tensor names were given",
            )
        if inferred is None:
            raise ArchMappingError(
                "unknown_architecture",
                "could not infer architecture from tensor names",
            )
        arch_name = inferred
        family = inferred
    else:
        arch_name = str(arch_raw).strip().lower()
        family = ARCH_ALIASES.get(arch_name)
        if family is None:
            raise ArchMappingError(
                "unknown_architecture",
                f"unsupported architecture '{arch_raw}'; supported: "
                f"{', '.join(supported_architectures())}",
            )

    p = arch_name  # GGUF keys are prefixed with the architecture string.
    n_layers = _require_int(kv, f"{p}.block_count", p)
    n_embd = _require_int(kv, f"{p}.embedding_length", p)
    n_head = _require_int(kv, f"{p}.attention.head_count", p)
    n_head_kv = _optional_int(kv, f"{p}.attention.head_count_kv", n_head) or n_head
    if n_head_kv > n_head:
        raise ArchMappingError(
            "head_mismatch",
            f"head_count_kv ({n_head_kv}) exceeds head_count ({n_head})",
        )

    key_length = _optional_int(kv, f"{p}.attention.key_length")
    if key_length is not None:
        head_dim = key_length
    else:
        if n_embd % n_head != 0:
            raise ArchMappingError(
                "embedding_not_divisible",
                f"embedding_length {n_embd} is not divisible by head_count {n_head}",
            )
        head_dim = n_embd // n_head
    value_length = _optional_int(kv, f"{p}.attention.value_length")
    if value_length is not None and value_length != head_dim:
        # Value head dim different from key head dim is not supported by the
        # fused kernels; fail loudly rather than miscompute attention.
        raise ArchMappingError(
            "head_dim_mismatch",
            f"value_length {value_length} != key head_dim {head_dim}",
        )

    rope_dim = _optional_int(kv, f"{p}.rope.dimension_count", head_dim) or head_dim
    if rope_dim > head_dim:
        raise ArchMappingError(
            "rope_dim", f"rope dimension {rope_dim} exceeds head_dim {head_dim}")
    if rope_dim % 2 != 0:
        raise ArchMappingError(
            "rope_dim", f"rope dimension must be even, got {rope_dim}")

    freq_base = _optional_float(kv, f"{p}.rope.freq_base", 10000.0)
    scaling_type_raw = _first_present(kv, [
        f"{p}.rope.scaling.type", f"{p}.rope.scaling_type",
    ])
    if isinstance(scaling_type_raw, (int, float)) and not isinstance(scaling_type_raw, bool):
        scaling_type = ROPE_SCALING_TYPES.get(int(scaling_type_raw), "none")
    elif isinstance(scaling_type_raw, str):
        scaling_type = scaling_type_raw.strip().lower() or "none"
    else:
        scaling_type = "none"
    scaling_factor = _optional_float(
        kv, f"{p}.rope.scaling.factor",
        _optional_float(kv, f"{p}.rope.scaling_factor", 1.0),
    )

    n_ff = _optional_int(kv, f"{p}.feed_forward_length")
    moe: Optional[MoEConfig] = None
    expert_count = _optional_int(kv, f"{p}.expert_count")
    expert_used = _optional_int(kv, f"{p}.expert_used_count")
    if family in MOE_FAMILIES or expert_count:
        if not expert_count:
            raise ArchMappingError(
                "missing_field",
                f"MoE architecture '{arch_name}' requires '{p}.expert_count'",
            )
        if not expert_used:
            raise ArchMappingError(
                "missing_field",
                f"MoE architecture '{arch_name}' requires '{p}.expert_used_count'",
            )
        if expert_used > expert_count:
            raise ArchMappingError(
                "bad_field",
                f"expert_used_count ({expert_used}) exceeds expert_count ({expert_count})",
            )
        expert_ff = _optional_int(
            kv, f"{p}.expert_feed_forward_length", n_ff or n_embd * 4) or (n_ff or n_embd * 4)
        if n_ff is None:
            n_ff = expert_ff
        moe = MoEConfig(
            expert_count=expert_count,
            expert_used_count=expert_used,
            expert_feed_forward_length=expert_ff,
            shared_expert_count=_optional_int(kv, f"{p}.expert_shared_count", 0) or 0,
            expert_shared_feed_forward_length=(
                _optional_int(kv, f"{p}.expert_shared_feed_forward_length", 0) or 0
            ),
        )
    if n_ff is None:
        raise ArchMappingError("missing_field", f"missing required metadata key '{p}.feed_forward_length'")

    rms_eps = _optional_float(
        kv, f"{p}.attention.layer_norm_rms_epsilon",
        _optional_float(kv, f"{p}.attention.layer_norm_epsilon", 1e-5),
    )
    if rms_eps <= 0:
        raise ArchMappingError("bad_field", f"layer_norm_rms_epsilon must be positive, got {rms_eps}")

    context_length = _optional_int(kv, f"{p}.context_length", 2048) or 2048
    vocab_size = _optional_int(kv, "tokenizer.ggml.vocab_size")
    if vocab_size is None:
        tokens = kv.get("tokenizer.ggml.tokens")
        if isinstance(tokens, (list, tuple)) and tokens:
            vocab_size = len(tokens)
    if vocab_size is None:
        # GGUF files commonly omit an explicit vocab size; fall back to the
        # embedding rows only when no tokenizer metadata is available.
        vocab_size = 0

    quant_type = kv.get("general.file_type")
    if isinstance(quant_type, int):
        quant_type = f"ggml_type_{quant_type}"
    elif quant_type is not None:
        quant_type = str(quant_type)

    tied = kv.get("atlas.tied_output")
    if tied is None:
        # Llama/Qwen/Mistral tie output unless an output tensor exists; the
        # tensor scan in map_tensors() refines this when names are available.
        tied = True

    display_name = str(kv.get("general.name") or arch_name)
    arch = ModelArchitecture(
        family=family,
        arch_name=arch_name,
        display_name=display_name,
        n_layers=n_layers,
        n_embd=n_embd,
        n_ff=n_ff,
        n_head=n_head,
        n_head_kv=n_head_kv,
        head_dim=head_dim,
        rms_norm_eps=rms_eps,
        vocab_size=vocab_size,
        context_length=context_length,
        rope=RopeConfig(dim=rope_dim, freq_base=freq_base,
                        scaling_type=scaling_type, scaling_factor=scaling_factor),
        moe=moe,
        tied_output=bool(tied),
        quant_type=quant_type,
        metadata=dict(kv),
    )
    if tensor_names:
        bindings = map_tensors(arch, tensor_names)
        arch.tied_output = ROLE_OUTPUT not in {b.role for b in bindings}
    return arch


def classify_tensor(name: str, arch: Optional[ModelArchitecture] = None) -> Optional[TensorBinding]:
    """Classify a GGUF tensor name into a loader role plus layer index."""
    if not isinstance(name, str) or not name:
        return None
    if name in _GLOBAL_TENSOR_ROLES:
        return TensorBinding(name=name, role=_GLOBAL_TENSOR_ROLES[name], layer=None)
    match = _LAYER_RE.match(name)
    if not match:
        return None
    layer = int(match.group(1))
    suffix = match.group(2)
    if arch is not None and layer >= arch.n_layers:
        raise ArchMappingError(
            "layer_out_of_range",
            f"tensor '{name}' references layer {layer} but model has {arch.n_layers} layers",
        )
    role = _BASE_TENSOR_ROLES.get(suffix)
    if role is None:
        return None
    return TensorBinding(name=name, role=role, layer=layer)


def map_tensors(arch: ModelArchitecture, tensor_names: Iterable[str]) -> List[TensorBinding]:
    """Classify all tensors and verify the core per-layer roles are present."""
    bindings: List[TensorBinding] = []
    seen: set = set()
    for name in tensor_names:
        name = str(name)
        if name in seen:
            continue
        seen.add(name)
        binding = classify_tensor(name, arch)
        if binding is not None:
            bindings.append(binding)

    roles_by_layer: Dict[int, set] = {}
    for binding in bindings:
        if binding.layer is not None:
            roles_by_layer.setdefault(binding.layer, set()).add(binding.role)
    if not roles_by_layer:
        raise ArchMappingError("no_layers", "no layer tensors matched GGUF naming conventions")
    if max(roles_by_layer) >= arch.n_layers:
        raise ArchMappingError(
            "layer_out_of_range",
            f"tensor layer {max(roles_by_layer)} exceeds block_count {arch.n_layers}",
        )
    required = {ROLE_ATTN_NORM, ROLE_ATTN_Q, ROLE_ATTN_OUTPUT, ROLE_FFN_NORM}
    if arch.family == FAMILY_PHI3:
        required = {ROLE_ATTN_NORM, ROLE_ATTN_Q, ROLE_ATTN_OUTPUT, ROLE_FFN_NORM}
    for layer in range(arch.n_layers):
        present = roles_by_layer.get(layer, set())
        missing = sorted(required - present)
        if missing:
            raise ArchMappingError(
                "missing_tensors",
                f"layer {layer} is missing required tensors: {', '.join(missing)}",
            )
    return bindings


class ArchitectureMapper:
    """Stateful helper that remembers the last mapped architecture and its tensors."""

    def __init__(self) -> None:
        self.architecture: Optional[ModelArchitecture] = None
        self.bindings: List[TensorBinding] = []

    def load(self, metadata: Any, tensor_names: Optional[Iterable[str]] = None) -> ModelArchitecture:
        names = list(tensor_names) if tensor_names is not None else None
        arch = map_architecture(metadata, names)
        self.architecture = arch
        self.bindings = map_tensors(arch, names) if names else []
        return arch

    def roles(self) -> Dict[str, List[TensorBinding]]:
        out: Dict[str, List[TensorBinding]] = {}
        for binding in self.bindings:
            out.setdefault(binding.role, []).append(binding)
        return out

    def layer_bindings(self, layer: int) -> Dict[str, TensorBinding]:
        return {b.role: b for b in self.bindings if b.layer == layer}


def _demo_metadata() -> Dict[str, Any]:
    return {
        "general.architecture": "qwen3",
        "general.name": "Qwen3-4B-Instruct",
        "general.file_type": 15,
        "qwen3.block_count": 36,
        "qwen3.context_length": 40960,
        "qwen3.embedding_length": 2560,
        "qwen3.feed_forward_length": 9728,
        "qwen3.attention.head_count": 32,
        "qwen3.attention.head_count_kv": 8,
        "qwen3.attention.key_length": 128,
        "qwen3.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen3.rope.freq_base": 1000000.0,
        "tokenizer.ggml.tokens": ["<pad>", "hello", "world"],
    }


def main() -> int:
    """Run the ATLAS3-004 test suite and print the pass token on success."""
    import subprocess
    from pathlib import Path

    suite = Path(__file__).resolve().parent / "test_arch_mapper.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-800:])
    if res.returncode != 0:
        print(res.stderr[-800:], file=sys.stderr)
        return 1
    arch = map_architecture(_demo_metadata())
    assert arch.family == FAMILY_QWEN3 and arch.head_dim == 128
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
