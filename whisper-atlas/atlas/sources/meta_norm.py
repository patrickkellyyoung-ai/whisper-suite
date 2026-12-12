"""Cross-format metadata normalizer (ATLAS-077).

One :class:`ModelMetadata` for both worlds: a GGUF file's KV metadata and a
HuggingFace ``config.json`` next to Safetensors shards are reduced to the same
canonical architecture fields by :mod:`atlas.sources.arch_normalize`, so a
model's identity can be checked before either copy is executed.

Two honesty rules make the comparison trustworthy:

* GGUF stores floats as float32. ``rms_norm_eps`` written as ``1e-6`` in
  ``config.json`` comes back as ``9.999999974752427e-07`` from GGUF, so every
  float is rounded to float32 before it is stored or compared. Without this a
  byte-identical model looks like it disagrees with itself.
* A field that only one source states (the golden llama GGUF carries no norm
  epsilon) is never invented and never silently dropped: it is listed under
  ``unstated`` and excluded from the strict ``identical`` verdict.

Pass token: ``ATLAS-077 PASS``.
"""
from __future__ import annotations

import json
import os
import struct
import sys
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from atlas.errors import InvalidModelError  # noqa: E402
from atlas.sources.arch_normalize import (  # noqa: E402
    ARCH_CONFIG_KEYS,
    diff_arch_configs,
    normalize_gguf_arch,
    normalize_hf_config,
    shared_keys,
)

__all__ = [
    "ModelMetadata",
    "Comparison",
    "compare_metadata",
    "load_metadata",
    "main",
]

PASS_TOKEN = "ATLAS-077 PASS"
GGUF_MAGIC = b"GGUF"
_HF_EXTRAS = ("architectures", "model_type", "torch_dtype", "tie_word_embeddings")
_GGUF_EXTRAS = ("general.name", "general.alignment", "general.quantization_version",
                "general.file_type")


def _f32(value: Any) -> Any:
    """Round a float to float32 precision, because GGUF stores float32."""
    if isinstance(value, bool) or not isinstance(value, float):
        return value
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _normalize_floats(config: Mapping[str, Any]) -> dict:
    return {key: _f32(value) for key, value in config.items()}


@dataclass(eq=False)
class ModelMetadata:
    """Canonical, format-independent description of a model's architecture."""

    architecture: str
    config: dict
    source_format: str                       # "gguf" | "hf-config"
    source_path: str = ""
    extras: dict = field(default_factory=dict)
    unstated: tuple = ()                     # canonical keys this source cannot state

    def to_dict(self) -> dict:
        return {
            "architecture": self.architecture,
            "config": {k: self.config[k] for k in ARCH_CONFIG_KEYS if k in self.config},
            "source_format": self.source_format,
            "source_path": self.source_path,
            "extras": self.extras,
            "unstated": list(self.unstated),
        }

    def as_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    # Equality is the same verdict as compare_metadata(): same architecture and
    # no disagreement on any canonical field both sides state. Fields only one
    # side states are exposed through Comparison.unstated / strict=True, not by
    # pretending the two files said the same thing.
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ModelMetadata):
            return NotImplemented
        return compare_metadata(self, other).identical

    __hash__ = None  # mutable dataclass


@dataclass(frozen=True)
class Comparison:
    """Result of comparing two ``ModelMetadata`` objects."""

    identical: bool
    architecture_match: bool
    conflicts: dict          # key -> (left_value, right_value), stated by both
    shared: tuple
    unstated: dict           # "left" / "right" -> keys only that side states

    def to_dict(self) -> dict:
        return {
            "identical": self.identical,
            "architecture_match": self.architecture_match,
            "conflicts": {k: list(v) for k, v in self.conflicts.items()},
            "shared": list(self.shared),
            "unstated": {side: list(keys) for side, keys in self.unstated.items()},
        }

    def explain(self) -> str:
        if self.conflicts:
            return "conflict: " + ", ".join(
                f"{k} {a!r} != {b!r}" for k, (a, b) in self.conflicts.items())
        if not self.architecture_match:
            return "different architectures"
        if self.unstated.get("left") or self.unstated.get("right"):
            return ("identical on all shared fields; unstated by one side: "
                    + ", ".join(sorted(self.unstated.get("left", ()) + self.unstated.get("right", ()))))
        return "identical on every canonical field"


def _gguf_metadata(source: Any) -> tuple[dict, dict, str]:
    from atlas.sources.gguf_source import GgufTensorSource  # local: avoids import cycle

    if isinstance(source, GgufTensorSource):
        raw, shapes, path = source.metadata(), {t.name: t.shape for t in source.list_tensors()}, ""
    else:
        with GgufTensorSource(source) as opened:
            raw = opened.metadata()
            shapes = {t.name: t.shape for t in opened.list_tensors()}
            path = os.fspath(source)
    config = normalize_gguf_arch(raw, shapes)
    extras = {key: raw[key] for key in _GGUF_EXTRAS if key in raw}
    extras["tensor_count"] = len(shapes)
    return config, extras, path


def load_metadata(path: str) -> ModelMetadata:
    """Load metadata for a GGUF file or a HuggingFace ``config.json``.

    The format is sniffed from the file, not the extension: a GGUF starts with
    the ``GGUF`` magic, a config is JSON.
    """
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise InvalidModelError(cause=f"metadata source not found: {path}")
    with open(path, "rb") as handle:
        head = handle.read(4)
    if head == GGUF_MAGIC:
        config, extras, real_path = _gguf_metadata(path)
        return _make_metadata(architecture=config.pop("architecture"), config=config,
                        source_format="gguf", source_path=real_path or path, extras=extras,
                        unstated=tuple(k for k in ARCH_CONFIG_KEYS
                                       if k not in config and k != "architecture"))
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except (OSError, ValueError) as exc:
        raise InvalidModelError(cause=f"cannot read JSON config {path}: {exc}") from exc
    return metadata_from_hf_config(raw, path=path)


def _make_metadata(**kwargs) -> ModelMetadata:
    """Construct a ModelMetadata with float32-normalised floats.

    Kept as a small function so every construction path applies the same
    rounding rule; GGUF-derived and HF-derived floats must compare equal.
    """
    kwargs["config"] = _normalize_floats(kwargs["config"])
    return ModelMetadata(**kwargs)


def metadata_from_hf_config(config: Mapping[str, Any], path: str = "") -> ModelMetadata:
    canonical = normalize_hf_config(config)
    architecture = canonical.pop("architecture")
    extras = {key: config[key] for key in _HF_EXTRAS if key in config}
    return _make_metadata(
        architecture=architecture,
        config=canonical,
        source_format="hf-config",
        source_path=path,
        extras=extras,
        unstated=tuple(k for k in ARCH_CONFIG_KEYS
                       if k not in canonical and k != "architecture"),
    )


def compare_metadata(left: ModelMetadata, right: ModelMetadata, *, strict: bool = False) -> Comparison:
    """Compare two metadata objects.

    ``identical`` means: same architecture and no canonical field stated by
    both sides disagrees. With ``strict=True`` a field only one side states
    also breaks identity, so the caller can demand full confirmation.
    """
    conflicts = diff_arch_configs(left.config, right.config)
    architecture_match = left.architecture == right.architecture
    only_left = [k for k in ARCH_CONFIG_KEYS
                 if k in left.config and k not in right.config]
    only_right = [k for k in ARCH_CONFIG_KEYS
                  if k in right.config and k not in left.config]
    identical = architecture_match and not conflicts
    if strict and (only_left or only_right):
        identical = False
    return Comparison(
        identical=identical,
        architecture_match=architecture_match,
        conflicts=conflicts,
        shared=tuple(shared_keys(left.config, right.config)),
        unstated={"left": only_left, "right": only_right},
    )


def main(argv: Optional[list] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        root = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), "fixtures")
        failures = 0
        for tag in ("golden_llama_tiny", "golden_qwen2_tiny"):
            with open(os.path.join(root, tag, "single_safetensors", "config.json"),
                      "r", encoding="utf-8") as handle:
                hf = metadata_from_hf_config(json.load(handle))
            gguf = load_metadata(os.path.join(root, tag, "model_f32.gguf"))
            result = compare_metadata(gguf, hf)
            print(f"{tag}: {result.explain()}")
            print(json.dumps(result.to_dict(), indent=2))
            failures += 0 if result.identical and not result.conflicts else 1
        if failures:
            print(f"{failures} fixture pair(s) disagreed", file=sys.stderr)
            return 1
        print(PASS_TOKEN)
        return 0

    for path in argv:
        print(load_metadata(path).as_json())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
