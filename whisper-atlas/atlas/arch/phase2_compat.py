"""Honest Phase 2 compatibility checker (header-only) for Whisper ATLAS.

Given nothing but a GGUF header - KV metadata plus tensor infos, never the
payload - classify a model file into exactly one status:

  SUPPORTED        architecture recognised, every tensor dtype supported,
                   core hyper-parameters complete. Runs dense, in place.
  PARTIAL_OFFLOAD  runnable, but not everything stays resident: an MoE
                   whose experts may spill to RAM/CPU by design, or a model
                   whose only unsupported tensors are expert tensors while
                   the dense spine is fully supported.
  UNSUPPORTED      unknown architecture, an unsupported dtype in the spine,
                   missing core hyper-parameters, or a malformed header.

The checker is deliberately conservative: it claims SUPPORTED only when
every gate it can see from the header passes. Tensor payloads are never
read, so classification is O(header) even on multi-GB files, and a file
that fails to parse classifies as UNSUPPORTED with the parse error as its
reason rather than raising into the caller.
"""

from __future__ import annotations

import json
import mmap
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas.arch.gguf_config import (  # noqa: E402
    GGUFConfigError,
    HyperParams,
    config_from_metadata,
)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PathLike = Union[str, Path]

# GGUF tensor type id -> name (gguf/ggml spec enum, matching
# atlas/sources/gguf_source.py's decode tables, incl. the ATLAS fixture's
# per-tensor-scaled I8 payload at type 24).
TENSOR_TYPES: Dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 30: "BF16",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M",
    34: "TQ1_0", 35: "TQ2_0",
}

# Dtypes the Phase 2 engines execute today (the gguf_source decode tables,
# minus the ternary TQ types). Anything else is reported, never silently
# treated as supported.
SUPPORTED_TYPES = frozenset({
    "F32", "F16", "BF16", "F64", "I8", "I16", "I32", "I64",
    "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q8_1",
    "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K",
    "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ3_S", "IQ2_S", "IQ4_NL", "IQ4_XS", "IQ1_S", "IQ1_M",
})

SUPPORTED_ARCHITECTURES = frozenset({
    "llama", "llama-moe", "qwen2", "qwen3", "qwen35", "deepseek2",
    "gemma3", "mistral3", "gpt-oss",
})

STATUS_SUPPORTED = "SUPPORTED"
STATUS_PARTIAL = "PARTIAL_OFFLOAD"
STATUS_UNSUPPORTED = "UNSUPPORTED"


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: Tuple[int, ...]
    type_id: int
    offset: int

    @property
    def type_name(self) -> str:
        return TENSOR_TYPES.get(self.type_id, f"UNKNOWN({self.type_id})")

    @property
    def elements(self) -> int:
        total = 1
        for dim in self.dims:
            total *= dim
        return total

    @property
    def is_expert_tensor(self) -> bool:
        return "_exps" in self.name or "expert" in self.name


@dataclass
class CompatReport:
    status: str
    path: str = ""
    architecture: Optional[str] = None
    reasons: Tuple[str, ...] = ()
    tensor_count: int = 0
    breakdown: Dict[str, Dict[str, int]] = field(default_factory=dict)
    estimated_weight_bytes: int = 0
    hyperparams: Optional[HyperParams] = None

    @property
    def supported(self) -> bool:
        return self.status == STATUS_SUPPORTED

    @property
    def runnable(self) -> bool:
        return self.status in (STATUS_SUPPORTED, STATUS_PARTIAL)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "supported": self.supported,
            "runnable": self.runnable,
            "path": self.path,
            "architecture": self.architecture,
            "reasons": list(self.reasons),
            "tensor_count": self.tensor_count,
            "breakdown": self.breakdown,
            "estimated_weight_bytes": self.estimated_weight_bytes,
            "hyperparams": self.hyperparams.to_dict() if self.hyperparams else None,
        }


def classify_tensors(
    hyperparams: HyperParams,
    tensors: Sequence[TensorInfo],
    bytes_per_weight: float = 0.5,
) -> CompatReport:
    """Classify from already-parsed header data (pure, unit-testable)."""
    reasons: List[str] = []
    breakdown: Dict[str, Dict[str, int]] = {}
    unsupported_spine: List[str] = []
    unsupported_expert: List[str] = []
    estimated = 0

    for tensor in tensors:
        category = "expert" if tensor.is_expert_tensor else "spine"
        bucket = breakdown.setdefault(category, {})
        bucket[tensor.type_name] = bucket.get(tensor.type_name, 0) + 1
        estimated += int(round(tensor.elements * bytes_per_weight))
        if tensor.type_name not in SUPPORTED_TYPES:
            (unsupported_expert if tensor.is_expert_tensor else unsupported_spine).append(
                f"{tensor.name} ({tensor.type_name})"
            )

    arch = hyperparams.architecture
    if arch not in SUPPORTED_ARCHITECTURES:
        reasons.append(f"unsupported architecture: {arch}")
    missing_core = [n for n in ("context_length", "embedding_length", "block_count", "head_count")
                    if getattr(hyperparams, n) is None]
    if missing_core:
        reasons.append(f"missing core hyper-parameters: {', '.join(missing_core)}")
    if unsupported_spine:
        reasons.append(f"unsupported spine tensor types: {', '.join(sorted(unsupported_spine)[:5])}")

    if reasons:
        status = STATUS_UNSUPPORTED
    elif unsupported_expert:
        status = STATUS_PARTIAL
        reasons.append(
            f"unsupported expert tensor types offloaded to CPU: {', '.join(sorted(unsupported_expert)[:5])}"
        )
    elif hyperparams.is_moe:
        status = STATUS_PARTIAL
        reasons.append("MoE model: experts are cache-resident and may offload to RAM/CPU")
    else:
        status = STATUS_SUPPORTED
        reasons.append("architecture, dtypes and core hyper-parameters all supported")

    return CompatReport(
        status=status,
        architecture=arch,
        reasons=tuple(reasons),
        tensor_count=len(tensors),
        breakdown=breakdown,
        estimated_weight_bytes=estimated,
        hyperparams=hyperparams,
    )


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
        scalars = {0: ("B", 1), 1: ("b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4),
                   5: ("<i", 4), 6: ("<f", 4), 7: ("?", 1), 10: ("<Q", 8),
                   11: ("<q", 8), 12: ("<d", 8)}
        if vtype in scalars:
            fmt, size = scalars[vtype]
            return struct.unpack(fmt, self.take(size))[0]
        if vtype == 8:
            return self.string()
        if vtype == 9:
            elem_type = self.u32()
            return [self.value(elem_type) for _ in range(self.u64())]
        raise GGUFConfigError(f"unknown GGUF metadata type {vtype}")


def read_header_tensors(path: PathLike) -> Tuple[Dict[str, Any], List[TensorInfo]]:
    """Parse KV metadata + tensor infos from a GGUF header (never payload)."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"not a regular file: {target}")
    with open(target, "rb") as handle:
        mm = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            cursor = _Cursor(mm)
            if cursor.take(4) != b"GGUF":
                raise GGUFConfigError(f"bad GGUF magic in {target.name}")
            version = cursor.u32()
            if version not in (2, 3):
                raise GGUFConfigError(f"unsupported GGUF version {version} in {target.name}")
            tensor_count = cursor.u64()
            kv_count = cursor.u64()
            metadata: Dict[str, Any] = {}
            for _ in range(kv_count):
                key = cursor.string()
                metadata[key] = cursor.value(cursor.u32())
            tensors = []
            for _ in range(tensor_count):
                name = cursor.string()
                dims = tuple(cursor.u64() for _ in range(cursor.u32()))
                type_id = cursor.u32()
                offset = cursor.u64()
                tensors.append(TensorInfo(name, dims, type_id, offset))
            return metadata, tensors
        finally:
            mm.close()


def classify_file(path: PathLike, bytes_per_weight: float = 0.5) -> CompatReport:
    """Classify one GGUF file header-only; malformed files are UNSUPPORTED."""
    target = Path(path)
    try:
        metadata, tensors = read_header_tensors(target)
    except (GGUFConfigError, FileNotFoundError, OSError) as exc:
        return CompatReport(
            status=STATUS_UNSUPPORTED,
            path=str(target),
            reasons=(f"unreadable GGUF header: {exc}",),
        )
    hyperparams = config_from_metadata(metadata, tensor_count=len(tensors))
    report = classify_tensors(hyperparams, tensors, bytes_per_weight=bytes_per_weight)
    report.path = str(target)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI: ``phase2_compat.py <file.gguf>`` prints the JSON report.

    With no argument, runs the self-check classification gates.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        report = classify_file(args[0])
        print(json.dumps(report.to_dict(), indent=2))
        print("ATLAS399_PHASE2_COMPAT_OK", file=sys.stderr)
        return 0

    ws = Path(__file__).resolve().parents[2]
    fixtures = ws / "fixtures" / "golden_llama_tiny"
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    for name in ("model_f32.gguf", "model_q8_0.gguf"):
        report = classify_file(fixtures / name)
        check(f"{name}: classified SUPPORTED", report.status == STATUS_SUPPORTED and report.supported)
        check(f"{name}: breakdown covers all tensors",
              sum(sum(bucket.values()) for bucket in report.breakdown.values()) == report.tensor_count > 0)
        check(f"{name}: weight estimate is positive", report.estimated_weight_bytes > 0)

    bad = classify_file(fixtures / "corrupt" / "bad_magic.gguf")
    check("bad-magic fixture is UNSUPPORTED, not an exception", bad.status == STATUS_UNSUPPORTED)
    truncated = classify_file(fixtures / "corrupt" / "truncated.gguf")
    check("truncated fixture is UNSUPPORTED, not an exception", truncated.status == STATUS_UNSUPPORTED)

    moe_meta = {
        "general.architecture": "llama",
        "llama.context_length": 4096, "llama.embedding_length": 1024,
        "llama.block_count": 4, "llama.attention.head_count": 16,
        "llama.expert_count": 8, "llama.expert_used_count": 2,
    }
    moe_hp = config_from_metadata(moe_meta)
    moe_report = classify_tensors(moe_hp, [TensorInfo("blk.0.ffn_gate_exps.weight", (1024,), 2, 0)])
    check("MoE fixture classifies PARTIAL_OFFLOAD", moe_report.status == STATUS_PARTIAL)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"ATLAS399_PHASE2_COMPAT_FAIL {failed}/{len(checks)}")
        return 1
    print(f"ATLAS399_PHASE2_COMPAT_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
