"""GGUF hyper-parameter extractor for Whisper ATLAS Phase 2 architectures.

Model config in GGUF lives in the header KV pairs, under architecture
prefixed keys (``llama.context_length``, ``deepseek2.expert_count``, ...).
This module reads that header - magic, version, tensor/KV counts, then
the KV pairs - with a bounds-checked cursor, and lifts the fields every
architecture plugin needs into one typed :class:`HyperParams`:

  context_length, embedding_length, block_count, head_count,
  head_count_kv, rope_theta, sliding_window, expert_count,
  experts_per_token, norm_rms_epsilon

Key spellings differ across Llama / Qwen2 / Qwen3.5 / DeepSeek2 / Gemma /
Mistral GGUF writers, so each field carries an ordered candidate list:
architecture-prefixed first, then the generic spellings other writers use.
A field no candidate matches stays ``None`` and is reported in
``missing`` - extraction never invents a hyper-parameter the file did not
declare. ``strict=True`` turns missing core fields into an error instead.

Header-only by design: tensor infos and payload are never parsed here, so
extraction is O(header) even on multi-GB files.
"""

from __future__ import annotations

import json
import mmap
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PathLike = Union[str, Path]

# GGUF metadata scalar types (spec): type id -> (struct fmt, byte size).
_SCALAR = {
    0: ("B", 1), 1: ("b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4),
    5: ("<i", 4), 6: ("<f", 4), 7: ("?", 1), 10: ("<Q", 8), 11: ("<q", 8),
    12: ("<d", 8),
}
_STRING = 8
_ARRAY = 9

CORE_FIELDS = ("context_length", "embedding_length", "block_count", "head_count")


class GGUFConfigError(ValueError):
    """Raised when a GGUF header is malformed or (strict) incomplete."""


@dataclass(frozen=True)
class HyperParams:
    architecture: str
    context_length: Optional[int] = None
    embedding_length: Optional[int] = None
    block_count: Optional[int] = None
    head_count: Optional[int] = None
    head_count_kv: Optional[int] = None
    rope_theta: Optional[float] = None
    sliding_window: Optional[int] = None
    expert_count: Optional[int] = None
    experts_per_token: Optional[int] = None
    norm_rms_epsilon: Optional[float] = None
    file_type: Optional[int] = None
    tensor_count: Optional[int] = None
    missing: Tuple[str, ...] = field(default_factory=tuple)
    raw_keys: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def head_dim(self) -> Optional[int]:
        """embedding_length / head_count when it divides evenly, else None."""
        if self.embedding_length and self.head_count:
            if self.embedding_length % self.head_count == 0:
                return self.embedding_length // self.head_count
        return None

    @property
    def is_moe(self) -> bool:
        return self.expert_count is not None and self.expert_count > 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "architecture": self.architecture,
            "context_length": self.context_length,
            "embedding_length": self.embedding_length,
            "block_count": self.block_count,
            "head_count": self.head_count,
            "head_count_kv": self.head_count_kv,
            "head_dim": self.head_dim,
            "rope_theta": self.rope_theta,
            "sliding_window": self.sliding_window,
            "expert_count": self.expert_count,
            "experts_per_token": self.experts_per_token,
            "is_moe": self.is_moe,
            "norm_rms_epsilon": self.norm_rms_epsilon,
            "file_type": self.file_type,
            "tensor_count": self.tensor_count,
            "missing": list(self.missing),
            "raw_key_count": len(self.raw_keys),
        }


def _candidates(arch: str, suffixes: Sequence[str]) -> List[str]:
    keys = [f"{arch}.{suffix}" for suffix in suffixes]
    keys.extend(suffixes)
    return keys


def _pick(metadata: Dict[str, Any], arch: str, suffixes: Sequence[str]) -> Any:
    for key in _candidates(arch, suffixes):
        if key in metadata:
            return metadata[key]
    return None


def _as_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def config_from_metadata(
    metadata: Dict[str, Any],
    tensor_count: Optional[int] = None,
    strict: bool = False,
) -> HyperParams:
    """Lift typed hyper-parameters out of a GGUF metadata dict.

    Works on any mapping with GGUF KV spellings, which is how the
    architecture variants (Llama, Qwen2/3.5, DeepSeek2, Gemma, Mistral)
    are unit-tested without thirteen real model files on disk.
    """
    arch_value = metadata.get("general.architecture")
    arch = str(arch_value) if arch_value else "llama"

    values: Dict[str, Any] = {
        "context_length": _as_int(_pick(metadata, arch, ["context_length", "max_position_embeddings"])),
        "embedding_length": _as_int(_pick(metadata, arch, ["embedding_length"])),
        "block_count": _as_int(_pick(metadata, arch, ["block_count"])),
        "head_count": _as_int(_pick(metadata, arch, ["attention.head_count"])),
        "head_count_kv": _as_int(_pick(metadata, arch, ["attention.head_count_kv", "attention.key_length_kv"])),
        "rope_theta": _as_float(_pick(metadata, arch, ["rope.freq_base", "rope.theta", "rope_freq_base"])),
        "sliding_window": _as_int(_pick(metadata, arch, ["attention.sliding_window", "sliding_window", "sliding_window_length"])),
        "expert_count": _as_int(_pick(metadata, arch, ["expert_count", "num_experts", "n_experts"])),
        "experts_per_token": _as_int(_pick(metadata, arch, ["expert_used_count", "num_experts_per_tok", "experts_per_token"])),
        "norm_rms_epsilon": _as_float(_pick(metadata, arch, ["attention.layer_norm_rms_epsilon", "layer_norm_rms_epsilon", "mlp.norm_epsilon"])),
        "file_type": _as_int(metadata.get("general.file_type")),
    }
    missing = tuple(name for name, value in values.items() if value is None and name != "file_type")
    params = HyperParams(
        architecture=arch,
        tensor_count=tensor_count,
        missing=missing,
        raw_keys=tuple(sorted(metadata.keys())),
        **values,
    )
    if strict:
        absent_core = [name for name in CORE_FIELDS if getattr(params, name) is None]
        if absent_core:
            raise GGUFConfigError(
                f"{arch} GGUF header is missing core hyper-parameters: {', '.join(absent_core)}"
            )
    return params


class _Cursor:
    """Bounds-checked little-endian cursor over a read-only mmap."""

    def __init__(self, mm: mmap.mmap):
        self.mm = mm
        self.pos = 0

    def take(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.mm):
            raise GGUFConfigError(f"truncated GGUF header at offset {self.pos}")
        chunk = self.mm[self.pos:end]
        self.pos = end
        return chunk

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def string(self) -> str:
        return self.take(self.u64()).decode("utf-8", errors="replace")

    def value(self, vtype: int) -> Any:
        if vtype in _SCALAR:
            fmt, size = _SCALAR[vtype]
            return struct.unpack(fmt, self.take(size))[0]
        if vtype == _STRING:
            return self.string()
        if vtype == _ARRAY:
            elem_type = self.u32()
            return [self.value(elem_type) for _ in range(self.u64())]
        raise GGUFConfigError(f"unknown GGUF metadata type {vtype}")


def read_gguf_metadata(path: PathLike) -> Tuple[Dict[str, Any], int, int]:
    """Parse only the GGUF header KV pairs. Returns (metadata, version, tensor_count)."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"not a regular file: {target}")
    with open(target, "rb") as handle:
        mm = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            cursor = _Cursor(mm)
            magic = cursor.take(4)
            if magic != b"GGUF":
                raise GGUFConfigError(f"bad GGUF magic {magic!r} in {target.name}")
            version = cursor.u32()
            if version not in (2, 3):
                raise GGUFConfigError(f"unsupported GGUF version {version} in {target.name}")
            tensor_count = cursor.u64()
            kv_count = cursor.u64()
            metadata: Dict[str, Any] = {}
            for _ in range(kv_count):
                key = cursor.string()
                metadata[key] = cursor.value(cursor.u32())
            return metadata, version, tensor_count
        finally:
            mm.close()


def extract_hyperparams(path: PathLike, strict: bool = False) -> HyperParams:
    """Extract typed hyper-parameters from a GGUF file's header."""
    metadata, _version, tensor_count = read_gguf_metadata(path)
    return config_from_metadata(metadata, tensor_count=tensor_count, strict=strict)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI: ``gguf_config.py <file.gguf>`` prints the config JSON.

    With no argument, runs the self-check against the golden fixtures.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        params = extract_hyperparams(args[0])
        print(json.dumps(params.to_dict(), indent=2))
        print("ATLAS382_GGUF_CONFIG_OK", file=sys.stderr)
        return 0

    ws = Path(__file__).resolve().parents[2]
    fixtures = [
        ws / "fixtures" / "golden_llama_tiny" / "model_f32.gguf",
        ws / "fixtures" / "golden_llama_tiny" / "model_q8_0.gguf",
    ]
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    for fixture in fixtures:
        params = extract_hyperparams(fixture)
        check(f"{fixture.name}: architecture extracted", params.architecture == "llama")
        check(
            f"{fixture.name}: core dims match the generator",
            params.embedding_length == 64
            and params.block_count == 2
            and params.head_count == 4
            and params.head_count_kv == 2
            and params.context_length == 256,
        )
        check(f"{fixture.name}: rope freq base is 10000.0", params.rope_theta == 10000.0)
        check(f"{fixture.name}: head_dim derives to 16", params.head_dim == 16)
        check(f"{fixture.name}: tensor count recorded", (params.tensor_count or 0) > 0)
        check(f"{fixture.name}: absent MoE fields stay honestly missing",
              params.expert_count is None and "expert_count" in params.missing)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"ATLAS382_GGUF_CONFIG_FAIL {failed}/{len(checks)}")
        return 1
    print(f"ATLAS382_GGUF_CONFIG_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
