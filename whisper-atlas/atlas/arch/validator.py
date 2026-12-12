"""Pre-execution architecture & tensor validator (ATLAS-083).

Runs BEFORE any weight or KV-cache memory is allocated and answers one
question: *can this config + this set of tensors be turned into a working
decoder-only (llama-family) model?* Every problem is collected - not just the
first - into a typed :class:`ValidationReport`, so a user sees the whole list
of what is wrong with a model in one go.

Checks
------
* hyperparameters present, integer, positive (bools rejected);
* ``d_model % n_heads == 0`` and an **even** ``head_dim`` (RoPE rotates pairs);
* ``n_kv_heads <= n_heads`` and ``n_heads % n_kv_heads == 0`` (GQA grouping);
* **layer count**: the layer indices present in the tensors must be exactly
  ``0..n_layers-1`` - fewer (truncated model) or more (config lies) both fail;
* **required tensors** for the architecture (embedding, per-layer attention /
  MLP / norm weights, final norm, output head unless tied), reported by name;
* **shapes** of every checked tensor against the resolved hyperparameters
  (q/k/v/o projections, gate/up/down, norms, embedding vs output vocab,
  optional biases when present);
* unknown / extra tensors are reported as warnings, never silently ignored.

Both Hugging Face names (``model.layers.0.self_attn.q_proj.weight``) and GGUF
names (``blk.0.attn_q.weight``) are accepted through
:mod:`atlas.sources.name_map`.

Use :func:`guarded_allocate` (or :func:`require_valid`) so allocation code
literally cannot run on an invalid model: the allocator callable is invoked
only after the report is clean.

Pass token for the self-check: ``ATLAS-083 PASS``.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from atlas.errors import InvalidModelError
from atlas.sources.name_map import UnknownTensorName, from_logical, layer_index, to_logical

__all__ = [
    "ArchValidationError",
    "Issue",
    "ValidationReport",
    "SUPPORTED_ARCHS",
    "validate_architecture",
    "validate_source",
    "require_valid",
    "guarded_allocate",
    "kv_geometry",
    "main",
]

PASS_TOKEN = "ATLAS-083 PASS"
SUPPORTED_ARCHS = ("llama", "mistral", "qwen2")
_MAX_LISTED_MISSING = 12

ERROR = "error"
WARN = "warn"

# Hyperparameter -> accepted config keys (HF style, then GGUF "{arch}.x" suffixes).
_HF_KEYS = {
    "d_model": ("hidden_size", "d_model", "n_embd"),
    "n_layers": ("num_hidden_layers", "n_layer", "n_layers"),
    "n_heads": ("num_attention_heads", "n_head", "n_heads"),
    "n_kv_heads": ("num_key_value_heads", "n_head_kv", "n_kv_heads"),
    "ff": ("intermediate_size", "n_inner", "ffn_dim"),
    "vocab": ("vocab_size", "n_vocab"),
    "head_dim": ("head_dim",),
}
_GGUF_SUFFIX = {
    "d_model": "embedding_length",
    "n_layers": "block_count",
    "n_heads": "attention.head_count",
    "n_kv_heads": "attention.head_count_kv",
    "ff": "feed_forward_length",
    "vocab": "vocab_size",
    "head_dim": "attention.key_length",
}
_REQUIRED_HYPER = ("d_model", "n_layers", "n_heads")


@dataclass(frozen=True)
class Issue:
    """One validation finding."""

    code: str
    message: str
    severity: str = ERROR
    tensor: Optional[str] = None
    field: Optional[str] = None
    expected: Any = None
    actual: Any = None

    def to_dict(self) -> dict:
        return {"code": self.code, "severity": self.severity, "message": self.message,
                "tensor": self.tensor, "field": self.field, "expected": self.expected, "actual": self.actual}


@dataclass
class ValidationReport:
    arch: Optional[str]
    hyper: dict
    issues: list = field(default_factory=list)
    tensors_checked: int = 0
    shape_order: str = "torch"
    notes: list = field(default_factory=list)

    @property
    def errors(self) -> list:
        return [i for i in self.issues if i.severity == ERROR]

    @property
    def warnings(self) -> list:
        return [i for i in self.issues if i.severity == WARN]

    @property
    def ok(self) -> bool:
        return not self.errors

    def codes(self) -> set:
        return {i.code for i in self.errors}

    def to_dict(self) -> dict:
        return {"ok": self.ok, "arch": self.arch, "hyper": dict(self.hyper), "tensors_checked": self.tensors_checked,
                "shape_order": self.shape_order, "notes": list(self.notes),
                "errors": [i.to_dict() for i in self.errors], "warnings": [i.to_dict() for i in self.warnings]}

    def summary(self, limit: int = 5) -> str:
        errs = self.errors
        head = "; ".join(f"{i.code}: {i.message}" for i in errs[:limit])
        more = f" (+{len(errs) - limit} more)" if len(errs) > limit else ""
        return f"{len(errs)} error(s): {head}{more}" if errs else "ok"


class ArchValidationError(InvalidModelError):
    """Raised before allocation when the architecture/tensors are unusable."""

    def __init__(self, report: ValidationReport):
        super().__init__(cause=report.summary())
        self.report = report


# --------------------------------------------------------------------------- helpers
def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _lookup(config: Mapping[str, Any], name: str, arch: Optional[str]) -> tuple:
    """Return (key, value) for hyperparameter ``name`` or (None, None)."""
    for key in _HF_KEYS[name]:
        if key in config:
            return key, config[key]
    suffix = _GGUF_SUFFIX[name]
    prefixes = [p for p in (arch, "llama") if p]
    for p in prefixes:
        key = f"{p}.{suffix}"
        if key in config:
            return key, config[key]
    return None, None


def _resolve_arch(config: Mapping[str, Any], arch: Optional[str]) -> Optional[str]:
    if arch:
        return str(arch).lower()
    for key in ("general.architecture", "model_type"):
        v = config.get(key)
        if isinstance(v, str) and v:
            return v.lower()
    archs = config.get("architectures")
    if isinstance(archs, (list, tuple)) and archs and isinstance(archs[0], str):
        m = re.match(r"([A-Za-z0-9]+?)(?:ForCausalLM|Model|$)", archs[0])
        return (m.group(1) if m else archs[0]).lower()
    return None


def _shape(t: Any) -> Optional[tuple]:
    """Shape of a TensorInfo-like object, a plain shape sequence, or a dict entry."""
    if hasattr(t, "shape"):
        t = t.shape
    elif isinstance(t, Mapping):
        t = t.get("shape")
    try:
        return tuple(int(x) for x in t)
    except (TypeError, ValueError):
        return None


def _normalise_tensors(tensors: Any) -> dict:
    """-> {name: shape-tuple}. Accepts {name: shape|info}, or an iterable of TensorInfo-like."""
    out: dict = {}
    if isinstance(tensors, Mapping):
        items = list(tensors.items())
    else:
        items = [(getattr(t, "name", None) or (t.get("name") if isinstance(t, Mapping) else None), t) for t in tensors]
    for name, t in items:
        if not isinstance(name, str) or not name:
            raise ValueError("every tensor needs a non-empty string name")
        shp = _shape(t)
        if shp is None:
            raise ValueError(f"tensor {name!r} has no usable shape")
        out[name] = shp
    return out


def _hyperparams(config: Mapping[str, Any], arch: Optional[str], issues: list) -> dict:
    hyper: dict = {}
    for name in _HF_KEYS:
        key, value = _lookup(config, name, arch)
        if key is None:
            if name in _REQUIRED_HYPER:
                issues.append(Issue("MISSING_FIELD", f"config has no {name} (looked for {', '.join(_HF_KEYS[name])})",
                                    field=name))
            continue
        if not _is_int(value) or value <= 0:
            issues.append(Issue("BAD_HYPERPARAM", f"{key}={value!r} must be a positive integer", field=name,
                                expected="positive int", actual=value))
            continue
        hyper[name] = int(value)
    if "n_kv_heads" not in hyper and "n_heads" in hyper and not any(i.field == "n_kv_heads" for i in issues):
        hyper["n_kv_heads"] = hyper["n_heads"]  # MHA when unspecified
    return hyper


def _check_head_geometry(hyper: dict, issues: list) -> None:
    d, h, kv = hyper.get("d_model"), hyper.get("n_heads"), hyper.get("n_kv_heads")
    explicit_hd = hyper.get("head_dim")
    if d and h:
        if explicit_hd is None:
            if d % h != 0:
                issues.append(Issue("D_MODEL_NOT_DIVISIBLE",
                                    f"d_model {d} is not divisible by n_heads {h}", field="n_heads",
                                    expected=f"d_model % n_heads == 0", actual=d % h))
            else:
                hyper["head_dim"] = d // h
        # With an explicit head_dim (e.g. qwen3) divisibility is not required.
    hd = hyper.get("head_dim")
    if hd is not None and hd % 2 != 0:
        issues.append(Issue("ODD_HEAD_DIM", f"head_dim {hd} is odd; rotary embeddings rotate pairs", field="head_dim",
                            expected="even", actual=hd))
    if h and kv:
        if kv > h:
            issues.append(Issue("KV_HEADS_EXCEED_HEADS", f"n_kv_heads {kv} > n_heads {h}", field="n_kv_heads",
                                expected=f"<= {h}", actual=kv))
        elif h % kv != 0:
            issues.append(Issue("KV_HEADS_NOT_DIVIDING", f"n_heads {h} is not a multiple of n_kv_heads {kv}",
                                field="n_kv_heads", expected="n_heads % n_kv_heads == 0", actual=h % kv))


def _layer_rules(hyper: dict) -> dict:
    """logical suffix -> (expected shape or None if unknown, required?)."""
    d, h, kv, hd, ff = (hyper.get(k) for k in ("d_model", "n_heads", "n_kv_heads", "head_dim", "ff"))
    q_out = h * hd if h and hd else None
    kv_out = kv * hd if kv and hd else None
    return {
        "attn_norm.weight": ((d,) if d else None, True),
        "mlp_norm.weight": ((d,) if d else None, True),
        "attn.q.weight": ((q_out, d) if q_out and d else None, True),
        "attn.k.weight": ((kv_out, d) if kv_out and d else None, True),
        "attn.v.weight": ((kv_out, d) if kv_out and d else None, True),
        "attn.o.weight": ((d, q_out) if q_out and d else None, True),
        "mlp.gate.weight": ((ff, d) if ff and d else None, True),
        "mlp.up.weight": ((ff, d) if ff and d else None, True),
        "mlp.down.weight": ((d, ff) if ff and d else None, True),
        "attn.q.bias": ((q_out,) if q_out else None, False),
        "attn.k.bias": ((kv_out,) if kv_out else None, False),
        "attn.v.bias": ((kv_out,) if kv_out else None, False),
        "attn.o.bias": ((d,) if d else None, False),
        "attn_norm.bias": ((d,) if d else None, False),
        "mlp_norm.bias": ((d,) if d else None, False),
    }


def _decide_shape_order(logical: dict, hyper: dict, requested: str) -> str:
    """'torch' (out,in) or 'ggml' (reversed). 'auto' decides ONCE from the embedding."""
    if requested in ("torch", "ggml"):
        return requested
    emb = logical.get("tok_embeddings.weight")
    d = hyper.get("d_model")
    if emb and len(emb) == 2 and d:
        if emb[1] == d:
            return "torch"
        if emb[0] == d:
            return "ggml"
    return "torch"


def _is_gguf_names(names: Iterable[str]) -> bool:
    return any(n.startswith("blk.") or n in ("token_embd.weight", "output_norm.weight") for n in names)


# --------------------------------------------------------------------------- main API
def validate_architecture(config: Mapping[str, Any], tensors: Any, *, arch: Optional[str] = None,
                          shape_order: str = "torch") -> ValidationReport:
    """Validate ``config`` + ``tensors`` and return a full report (never raises on bad models).

    ``tensors`` is ``{name: shape}``, ``{name: TensorInfo}`` or an iterable of
    TensorInfo-like objects. ``shape_order`` is ``"torch"`` (rows=out features),
    ``"ggml"`` (dims reversed) or ``"auto"`` (decided once from the embedding).
    """
    if shape_order not in ("torch", "ggml", "auto"):
        raise ValueError("shape_order must be 'torch', 'ggml' or 'auto'")
    issues: list = []
    notes: list = []
    resolved_arch = _resolve_arch(config, arch)
    if resolved_arch is None:
        issues.append(Issue("MISSING_ARCH", "cannot determine the architecture (no arch argument, general.architecture,"
                                            " model_type or architectures)", field="arch"))
    elif resolved_arch not in SUPPORTED_ARCHS:
        issues.append(Issue("UNSUPPORTED_ARCH", f"architecture {resolved_arch!r} is not supported "
                                                f"(supported: {', '.join(SUPPORTED_ARCHS)})", field="arch",
                            expected=list(SUPPORTED_ARCHS), actual=resolved_arch))

    hyper = _hyperparams(config, resolved_arch, issues)
    _check_head_geometry(hyper, issues)

    try:
        shapes = _normalise_tensors(tensors)
    except ValueError as exc:
        issues.append(Issue("BAD_TENSOR_LIST", str(exc)))
        return ValidationReport(resolved_arch, hyper, issues, 0, shape_order, notes)

    # Map every tensor to its logical name; collisions and unknown names are findings.
    logical: dict = {}
    source_name: dict = {}
    for name, shp in shapes.items():
        try:
            key = to_logical(name)
        except UnknownTensorName:
            issues.append(Issue("UNKNOWN_TENSOR", f"tensor {name!r} is not part of the {resolved_arch or 'decoder'} "
                                                  f"layout and was not checked", severity=WARN, tensor=name))
            continue
        if key in logical:
            issues.append(Issue("DUPLICATE_TENSOR", f"{name!r} and {source_name[key]!r} are the same logical tensor "
                                                    f"{key!r}", tensor=name))
            continue
        logical[key] = shp
        source_name[key] = name

    order = _decide_shape_order(logical, hyper, shape_order)
    if order == "ggml":
        logical = {k: tuple(reversed(v)) for k, v in logical.items()}
    notes.append(f"shape order: {order}")

    # Infer ff / vocab / head_dim from the weights when the config omits them (and say so).
    gate0 = logical.get("layers.0.mlp.gate.weight")
    if "ff" not in hyper and gate0 and len(gate0) == 2:
        hyper["ff"] = gate0[0]
        notes.append("intermediate size inferred from layers.0.mlp.gate.weight")
    emb = logical.get("tok_embeddings.weight")
    if "vocab" not in hyper and emb and len(emb) == 2:
        hyper["vocab"] = emb[0]
        notes.append("vocab size inferred from tok_embeddings.weight")

    # ---- layer count
    present_layers = sorted({layer_index(k) for k in logical if layer_index(k) is not None})
    n_layers = hyper.get("n_layers")
    if n_layers is not None:
        expected_layers = list(range(n_layers))
        if present_layers != expected_layers:
            missing = [i for i in expected_layers if i not in present_layers]
            extra = [i for i in present_layers if i >= n_layers]
            if extra:
                issues.append(Issue("UNEXPECTED_LAYER", f"tensors for layer(s) {extra[:8]} exist but config declares "
                                                        f"only {n_layers} layers", field="n_layers",
                                    expected=n_layers, actual=len(present_layers)))
            if missing:
                issues.append(Issue("LAYER_COUNT_MISMATCH",
                                    f"config declares {n_layers} layers but layer(s) {missing[:8]}"
                                    f"{'...' if len(missing) > 8 else ''} have no tensors "
                                    f"({len(present_layers)} present)", field="n_layers", expected=n_layers,
                                    actual=len(present_layers)))
    elif not present_layers:
        issues.append(Issue("NO_LAYERS", "no per-layer tensors found"))

    # ---- required tensors + shapes
    d, vocab = hyper.get("d_model"), hyper.get("vocab")
    tie = config.get("tie_word_embeddings")
    checked = 0
    missing_names: list = []

    def check(logical_name: str, expected: Optional[tuple], required: bool) -> None:
        nonlocal checked
        got = logical.get(logical_name)
        if got is None:
            if required:
                missing_names.append(logical_name)
            return
        checked += 1
        if expected is not None and any(e is None for e in expected):
            return
        if expected is not None and tuple(got) != tuple(expected):
            issues.append(Issue("SHAPE_MISMATCH", f"{source_name[logical_name]!r} has shape {tuple(got)}, expected "
                                                  f"{tuple(expected)}", tensor=source_name[logical_name],
                                expected=tuple(expected), actual=tuple(got)))

    check("tok_embeddings.weight", (vocab, d) if vocab and d else None, True)
    check("final_norm.weight", (d,) if d else None, True)
    if "final_norm.bias" in logical:
        check("final_norm.bias", (d,) if d else None, False)
    if "output.weight" in logical:
        check("output.weight", (vocab, d) if vocab and d else None, False)
    elif tie is True:
        notes.append("output head tied to the embedding (tie_word_embeddings=true)")
    elif tie is None and _is_gguf_names(source_name.values()):
        notes.append("output.weight absent: GGUF convention - head tied to the embedding")
    else:
        missing_names.append("output.weight")

    rules = _layer_rules(hyper)
    for i in (range(n_layers) if n_layers else present_layers):
        for suffix, (expected, required) in rules.items():
            check(f"layers.{i}.{suffix}", expected, required)

    if missing_names:
        # Name absent tensors in the convention the file itself uses (HF unless it looks like GGUF),
        # so the message can be matched against the user's own tensor list.
        convention = "gguf" if _is_gguf_names(source_name.values()) else "hf"

        def native(logical_name: str) -> str:
            try:
                return from_logical(logical_name, convention)
            except UnknownTensorName:
                return logical_name

        missing_names = [native(n) for n in missing_names]
        shown = missing_names[:_MAX_LISTED_MISSING]
        extra = f" (+{len(missing_names) - _MAX_LISTED_MISSING} more)" if len(missing_names) > _MAX_LISTED_MISSING else ""
        issues.append(Issue("MISSING_TENSOR", f"{len(missing_names)} required tensor(s) missing: "
                                              f"{', '.join(shown)}{extra}", expected=len(missing_names) and "present",
                            actual=missing_names[:_MAX_LISTED_MISSING]))

    return ValidationReport(resolved_arch, hyper, issues, checked, order, notes)


def validate_source(source: Any, config: Optional[Mapping[str, Any]] = None, *,
                    arch: Optional[str] = None) -> ValidationReport:
    """Validate an :class:`atlas.interfaces.TensorSource` (reads only metadata + tensor table)."""
    meta = source.metadata() or {}
    cfg = dict(config) if config is not None else dict(meta.get("config") or {})
    for key, value in meta.items():  # GGUF exposes its KV pairs directly
        if isinstance(key, str) and "." in key and key not in cfg:
            cfg[key] = value
    if arch is None and isinstance(meta.get("architecture"), str):
        arch = _resolve_arch({"architectures": [meta["architecture"]]}, None) if meta.get("config") else meta["architecture"]
    return validate_architecture(cfg, source.list_tensors(), arch=arch, shape_order="auto")


def require_valid(config: Mapping[str, Any], tensors: Any, *, arch: Optional[str] = None,
                  shape_order: str = "torch") -> ValidationReport:
    """Like :func:`validate_architecture` but raises :class:`ArchValidationError` on any error."""
    report = validate_architecture(config, tensors, arch=arch, shape_order=shape_order)
    if not report.ok:
        raise ArchValidationError(report)
    return report


def kv_geometry(report: ValidationReport) -> dict:
    """KV-cache geometry (n_layers, n_kv_heads, head_dim) of a *valid* report."""
    if not report.ok:
        raise ArchValidationError(report)
    h = report.hyper
    return {"n_layers": h["n_layers"], "n_kv_heads": h["n_kv_heads"], "head_dim": h["head_dim"]}


def guarded_allocate(config: Mapping[str, Any], tensors: Any, allocate: Callable[[dict], Any], *,
                     arch: Optional[str] = None, shape_order: str = "torch") -> Any:
    """Validate, and only if the model is sound call ``allocate(kv_geometry)``.

    An invalid model raises :class:`ArchValidationError` *before* ``allocate``
    is ever invoked, so no KV-cache (or other) memory is touched.
    """
    report = require_valid(config, tensors, arch=arch, shape_order=shape_order)
    return allocate(kv_geometry(report))


# --------------------------------------------------------------------------- self-check
def main(argv: Optional[Sequence[str]] = None) -> int:
    """Validate a model directory/file: ``python -m atlas.arch.validator PATH.safetensors``."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("usage: python -m atlas.arch.validator MODEL.safetensors", file=sys.stderr)
        return 2
    from atlas.sources.safetensors_source import SafetensorsTensorSource

    with SafetensorsTensorSource(argv[0]) as src:
        report = validate_source(src)
    print(json.dumps(report.to_dict(), indent=2, default=str))
    if report.ok:
        print(PASS_TOKEN)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
