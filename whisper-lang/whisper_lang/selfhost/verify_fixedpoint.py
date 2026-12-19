"""Bit-for-bit Stage-1 vs Stage-2 bytecode/IR equivalence verifier for WhisperLang."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class MismatchDetail:
    artifact: str
    reason: str
    stage1_sha256: Optional[str] = None
    stage2_sha256: Optional[str] = None
    first_diff_offset: Optional[int] = None


@dataclass(frozen=True)
class FixedPointReport:
    ok: bool
    total_artifacts: int
    matched: int
    mismatches: List[MismatchDetail]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _first_diff_offset(a: bytes, b: bytes) -> int:
    limit = min(len(a), len(b))
    for i in range(limit):
        if a[i] != b[i]:
            return i
    return limit


def verify_fixedpoint_bytes(
    stage1: Dict[str, bytes],
    stage2: Dict[str, bytes],
) -> FixedPointReport:
    """Compare Stage-1 and Stage-2 bytecode/IR artifacts bit-for-bit."""
    all_keys = sorted(set(stage1.keys()) | set(stage2.keys()))
    mismatches: List[MismatchDetail] = []
    matched = 0

    for key in all_keys:
        if key not in stage1:
            mismatches.append(MismatchDetail(key, "missing_in_stage1", None, _sha256(stage2[key])))
            continue
        if key not in stage2:
            mismatches.append(MismatchDetail(key, "missing_in_stage2", _sha256(stage1[key]), None))
            continue

        b1, b2 = stage1[key], stage2[key]
        if b1 == b2:
            matched += 1
        else:
            mismatches.append(
                MismatchDetail(
                    artifact=key,
                    reason="byte_mismatch",
                    stage1_sha256=_sha256(b1),
                    stage2_sha256=_sha256(b2),
                    first_diff_offset=_first_diff_offset(b1, b2),
                )
            )

    return FixedPointReport(
        ok=len(mismatches) == 0 and len(all_keys) > 0,
        total_artifacts=len(all_keys),
        matched=matched,
        mismatches=mismatches,
    )


def verify_fixedpoint_dirs(
    stage1_dir: Path,
    stage2_dir: Path,
    extensions: Tuple[str, ...] = (".wbc", ".wir", ".bin"),
) -> FixedPointReport:
    """Compare all matching bytecode/IR files across Stage-1 and Stage-2 output directories."""
    def _collect(root: Path) -> Dict[str, bytes]:
        out: Dict[str, bytes] = {}
        if not root.exists():
            return out
        for p in sorted(root.rglob("*")):
            if p.is_file() and (not extensions or p.suffix.lower() in extensions):
                out[str(p.relative_to(root)).replace("\\", "/")] = p.read_bytes()
        return out

    return verify_fixedpoint_bytes(_collect(stage1_dir), _collect(stage2_dir))


def main() -> int:
    s1 = {
        "lexer.wbc": b"\x57\x42\x43\x01\x00\x10\x20\x30",
        "parser.wir": b"fn main() -> i64 { ret 0 }\n",
    }
    s2_ok = {
        "lexer.wbc": b"\x57\x42\x43\x01\x00\x10\x20\x30",
        "parser.wir": b"fn main() -> i64 { ret 0 }\n",
    }
    rep_ok = verify_fixedpoint_bytes(s1, s2_ok)
    assert rep_ok.ok is True
    assert rep_ok.matched == 2
    assert rep_ok.mismatches == []

    s2_bad = {
        "lexer.wbc": b"\x57\x42\x43\x01\x00\x10\x21\x30",
        "parser.wir": b"fn main() -> i64 { ret 0 }\n",
    }
    rep_bad = verify_fixedpoint_bytes(s1, s2_bad)
    assert rep_bad.ok is False
    assert len(rep_bad.mismatches) == 1
    assert rep_bad.mismatches[0].first_diff_offset == 6

    print("PASS: WHISP2-061-R2 verify_fixedpoint verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
