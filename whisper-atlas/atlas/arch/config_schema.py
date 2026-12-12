"""Architecture config schema validator (ATLAS-092).

Validates the numeric hyperparameters of an architecture config (HF
``config.json`` or a GGUF-derived equivalent) before any model is loaded.
Every rejection is typed: :class:`ConfigSchemaError` carries the offending
``field``, the ``value`` that was supplied and the ``constraint`` it broke, so
callers can report precisely which hyperparameter is unusable instead of
failing later inside a kernel with a NaN or a division by zero.

Pass token: ``ATLAS-092 PASS``.
"""
from __future__ import annotations

import json
import sys
from typing import Any, Mapping, Optional

__all__ = [
    "ConfigSchemaError",
    "FIELD_SPECS",
    "FieldSpec",
    "canonical_config",
    "validate_config",
    "main",
]

PASS_TOKEN = "ATLAS-092 PASS"


class ConfigSchemaError(ValueError):
    """A hyperparameter is missing or outside its valid range."""

    code = "INVALID_HYPERPARAM"
    subsystem = "ARCH"

    def __init__(
        self,
        field: str,
        value: Any,
        constraint: str,
        message: Optional[str] = None,
        source_key: Optional[str] = None,
    ):
        self.field = field
        self.source_key = source_key or field
        self.value = value
        self.constraint = constraint
        super().__init__(message or f"{self.source_key}={value!r} violates {constraint}")

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "subsystem": self.subsystem,
            "field": self.field,
            "source_key": self.source_key,
            "value": self.value,
            "constraint": self.constraint,
            "message": str(self),
        }


class FieldSpec:
    """Declarative rule for one canonical hyperparameter."""

    __slots__ = ("name", "kind", "min_exclusive", "min_inclusive", "aliases", "required")

    def __init__(
        self,
        name: str,
        *,
        kind: str = "number",
        min_exclusive: Optional[float] = None,
        min_inclusive: Optional[float] = None,
        aliases: tuple = (),
        required: bool = False,
    ) -> None:
        self.name = name
        self.kind = kind
        self.min_exclusive = min_exclusive
        self.min_inclusive = min_inclusive
        self.aliases = tuple(aliases)
        self.required = required

    def describe(self) -> str:
        if self.min_exclusive is not None:
            return f"must be > {self.min_exclusive:g}"
        if self.min_inclusive is not None:
            return f"must be >= {self.min_inclusive:g}"
        return "must be a number"

    def check(self, source_key: str, value: Any) -> Any:
        def fail(constraint: str) -> None:
            raise ConfigSchemaError(self.name, value, constraint, source_key=source_key)

        # bool is an int subclass; `num_layers: true` must not pass as 1.
        if isinstance(value, bool):
            if self.kind == "boolean":
                return value
            fail(f"must be {self.kind}, not a boolean")
        if self.kind == "integer":
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            if not isinstance(value, int):
                fail("must be an integer")
        elif self.kind == "boolean":
            fail("must be a boolean")
        else:
            if not isinstance(value, (int, float)):
                fail("must be a number")
            if value != value or value in (float("inf"), float("-inf")):
                fail("must be a finite number")
        if self.min_exclusive is not None and not value > self.min_exclusive:
            fail(self.describe())
        if self.min_inclusive is not None and not value >= self.min_inclusive:
            fail(self.describe())
        return value


FIELD_SPECS = (
    FieldSpec("vocab_size", kind="integer", min_exclusive=0, required=True),
    FieldSpec("hidden_size", kind="integer", min_exclusive=0),
    FieldSpec("num_hidden_layers", kind="integer", min_exclusive=0),
    FieldSpec("num_attention_heads", kind="integer", min_exclusive=0),
    FieldSpec("num_key_value_heads", kind="integer", min_exclusive=0),
    FieldSpec("intermediate_size", kind="integer", min_exclusive=0),
    FieldSpec("max_position_embeddings", kind="integer", min_exclusive=0),
    FieldSpec("head_dim", kind="integer", min_exclusive=0),
    FieldSpec("rope_theta", min_exclusive=0, aliases=("rope_freq_base",)),
    FieldSpec(
        "norm_eps",
        min_exclusive=0,
        aliases=("rms_norm_eps", "layer_norm_eps", "norm_epsilon", "attention_layer_norm_eps"),
    ),
    FieldSpec("tie_word_embeddings", kind="boolean"),
)

_BY_NAME = {spec.name: spec for spec in FIELD_SPECS}


def _lookup(config: Mapping[str, Any], spec: FieldSpec):
    for key in (spec.name,) + spec.aliases:
        if key in config and config[key] is not None:
            return key, config[key]
    return None, None


def validate_config(config: Mapping[str, Any]) -> dict:
    """Validate *config* and return the canonical hyperparameters.

    Only fields the schema knows about are returned, under their canonical
    names (``rms_norm_eps`` becomes ``norm_eps``). Unknown keys are ignored so
    a full HF ``config.json`` can be passed straight through. Range violations
    and type mismatches raise :class:`ConfigSchemaError`.
    """
    if not isinstance(config, Mapping):
        raise ConfigSchemaError("<config>", config, "must be a mapping of hyperparameters")

    out: dict = {}
    for spec in FIELD_SPECS:
        key, value = _lookup(config, spec)
        if key is None:
            if spec.required:
                raise ConfigSchemaError(spec.name, None, f"is required ({spec.describe()})")
            continue
        out[spec.name] = spec.check(key, value)

    # Cross-field: grouped-query attention needs whole-number group sizes.
    heads = out.get("num_attention_heads")
    kv_heads = out.get("num_key_value_heads")
    hidden = out.get("hidden_size")
    head_dim = out.get("head_dim")
    if heads and kv_heads and heads % kv_heads:
        raise ConfigSchemaError(
            "num_key_value_heads", kv_heads, f"must divide num_attention_heads ({heads})"
        )
    if heads and hidden and hidden % heads:
        raise ConfigSchemaError(
            "hidden_size", hidden, f"must be divisible by num_attention_heads ({heads})"
        )
    if heads and head_dim and hidden and head_dim * heads != hidden:
        raise ConfigSchemaError(
            "head_dim", head_dim, f"must equal hidden_size / num_attention_heads ({hidden // heads})"
        )
    return out


def canonical_config(config: Mapping[str, Any]) -> dict:
    """Alias kept explicit for callers that want the normalised view."""
    return validate_config(config)


_SELF_CHECK = {
    "vocab_size": 256,
    "hidden_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
}


def _self_check() -> int:
    """Validate a known-good config and prove an invalid one is typed-rejected."""
    good = validate_config(_SELF_CHECK)
    assert good["vocab_size"] == 256 and good["norm_eps"] == 1e-6
    rejected = []
    for field, bad in (("vocab_size", 0), ("rope_theta", -1.0), ("norm_eps", 0.0)):
        try:
            validate_config({**_SELF_CHECK, field: bad})
        except ConfigSchemaError as exc:
            assert exc.field in (field, "norm_eps") and exc.constraint
            rejected.append(exc.to_dict())
        else:
            raise AssertionError(f"{field}={bad!r} was not rejected")
    print(json.dumps({"ok": True, "rejected": rejected}, indent=2))
    print(PASS_TOKEN)
    return 0


def main(argv: Optional[list] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        return _self_check()
    if len(argv) != 1:
        print("usage: python -m atlas.arch.config_schema <config.json>", file=sys.stderr)
        return 2
    try:
        with open(argv[0], "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except OSError as exc:
        print(f"cannot read {argv[0]}: {exc}", file=sys.stderr)
        return 2

    try:
        validated = validate_config(raw)
    except ConfigSchemaError as exc:
        print(json.dumps({"ok": False, "error": exc.to_dict()}, indent=2))
        return 1
    print(json.dumps({"ok": True, "config": validated}, indent=2))
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
