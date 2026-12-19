"""WHISP-205: Exhaustiveness & unreachable-arm analyzer for `match`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Set


@dataclass(frozen=True)
class MatchAnalysis:
    exhaustive: bool
    missing_variants: List[str]
    unreachable_arms: List[int]


BUILTIN_VARIANTS: Dict[str, Set[str]] = {
    "Result": {"Ok", "Err"},
    "Option": {"Some", "None"},
    "bool": {"true", "false"},
}


def analyze_match(
    target_type: str,
    arms: Sequence[str],
    enum_variants: Dict[str, Set[str]] | None = None,
) -> MatchAnalysis:
    known = dict(BUILTIN_VARIANTS)
    if enum_variants:
        known.update(enum_variants)
    expected = set(known.get(target_type, set()))

    covered: Set[str] = set()
    wildcard_seen = False
    unreachable: List[int] = []

    for idx, arm in enumerate(arms):
        if wildcard_seen or arm in covered:
            unreachable.append(idx)
            continue
        if arm == "_":
            wildcard_seen = True
            covered.update(expected)
        else:
            covered.add(arm)

    missing = sorted(expected - covered) if not wildcard_seen else []
    return MatchAnalysis(
        exhaustive=len(missing) == 0,
        missing_variants=missing,
        unreachable_arms=unreachable,
    )
