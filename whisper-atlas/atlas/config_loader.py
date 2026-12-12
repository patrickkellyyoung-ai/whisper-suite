"""Configuration precedence resolver (ATLAS-004).

Precedence (lowest -> highest):
    1. built-in defaults
    2. config file (JSON)
    3. environment variables (ATLAS_*)
    4. CLI overrides

Every resolved key records its source in ``EffectiveConfig.provenance``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from atlas.config import AtlasConfig

SOURCE_DEFAULT = "default"
SOURCE_FILE = "file"
SOURCE_ENV = "env"
SOURCE_CLI = "cli"

ENV_PREFIX = "ATLAS_"

# Field name -> (kind, env-var name). kind controls parsing of string input.
_FIELD_SPECS: dict[str, str] = {
    "model_roots": "list_str",
    "ports": "list_int",
    "thread_counts": "int",
    "gpu_limits": "int",
    "default_sampling": "any",
}

_DEFAULTS: dict[str, Any] = {
    "model_roots": [],
    "ports": [],
    "thread_counts": 1,
    "gpu_limits": 0,
    "default_sampling": None,
}


@dataclass
class EffectiveConfig:
    config: AtlasConfig
    provenance: dict[str, str] = field(default_factory=dict)

    def source_of(self, key: str) -> str:
        return self.provenance[key]


def _parse_value(kind: str, raw: Any) -> Any:
    """Coerce a raw value (from env/CLI strings or file JSON) to the field type."""
    if kind == "list_str":
        if isinstance(raw, str):
            return [p.strip() for p in raw.split(",") if p.strip()]
        return list(raw)
    if kind == "list_int":
        if isinstance(raw, str):
            return [int(p.strip()) for p in raw.split(",") if p.strip()]
        return [int(p) for p in raw]
    if kind == "int":
        if isinstance(raw, bool):
            raise ValueError("expected integer, got bool")
        return int(raw)
    return raw


def _load_file(path: Optional[os.PathLike | str]) -> dict[str, Any]:
    if path is None:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"config file {p} must contain a JSON object")
    unknown = set(data) - set(_FIELD_SPECS)
    if unknown:
        raise ValueError(f"unknown config keys in {p}: {sorted(unknown)}")
    return data


def _env_layer(environ: Mapping[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in _FIELD_SPECS:
        env_name = ENV_PREFIX + key.upper()
        if env_name in environ:
            out[key] = environ[env_name]
    return out


def resolve_config(
    config_file: Optional[os.PathLike | str] = None,
    cli_overrides: Optional[Mapping[str, Any]] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> EffectiveConfig:
    """Resolve the effective configuration with precedence and provenance."""
    env = os.environ if environ is None else environ
    cli = dict(cli_overrides or {})

    unknown_cli = set(cli) - set(_FIELD_SPECS)
    if unknown_cli:
        raise ValueError(f"unknown CLI override keys: {sorted(unknown_cli)}")

    values: dict[str, Any] = {}
    provenance: dict[str, str] = {}

    layers: Sequence[tuple[str, Mapping[str, Any]]] = (
        (SOURCE_FILE, _load_file(config_file)),
        (SOURCE_ENV, _env_layer(env)),
        (SOURCE_CLI, cli),
    )

    for key in _FIELD_SPECS:
        values[key] = _DEFAULTS[key]
        provenance[key] = SOURCE_DEFAULT

    for source, layer in layers:
        for key, raw in layer.items():
            values[key] = _parse_value(_FIELD_SPECS[key], raw)
            provenance[key] = source

    cfg = AtlasConfig(
        model_roots=list(values["model_roots"]),
        ports=list(values["ports"]),
        thread_counts=values["thread_counts"],
        gpu_limits=values["gpu_limits"],
        default_sampling=values["default_sampling"],
    )
    return EffectiveConfig(config=cfg, provenance=provenance)
