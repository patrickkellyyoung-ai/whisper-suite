"""Match exhaustiveness and unreachable-arm checks (WHISP-039).

An enum or tagged union is covered only when every variant appears in an
arm, or a wildcard arm appears. An arm is unreachable when an earlier arm
already matched the same variant, or when a wildcard came before it.
"""
from __future__ import annotations

import sys

# Running this file directly puts sema/ on sys.path, which shadows the
# stdlib `types` module with whisper_lang/sema/types.py.
if __name__ == "__main__" and sys.path:
    sys.path.pop(0)

from dataclasses import dataclass, field
from typing import Optional, Sequence

WILDCARD = "_"


class ExhaustError(ValueError):
    pass


@dataclass
class Arm:
    index: int
    variants: tuple[str, ...]
    wildcard: bool = False


@dataclass
class ExhaustReport:
    missing: list[str] = field(default_factory=list)
    unreachable: list[int] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.missing and not self.unreachable


def _parse_arm(index: int, pattern: object) -> Arm:
    if pattern == WILDCARD or pattern is None:
        return Arm(index, (), True)
    if isinstance(pattern, str):
        name = pattern.strip()
        if not name:
            raise ExhaustError("arm pattern is empty")
        if name == WILDCARD:
            return Arm(index, (), True)
        return Arm(index, (name,), False)
    if isinstance(pattern, (list, tuple)):
        if not pattern:
            raise ExhaustError("or-pattern is empty")
        names = []
        for item in pattern:
            if item == WILDCARD:
                return Arm(index, (), True)
            if not isinstance(item, str) or not item.strip():
                raise ExhaustError("or-pattern entries must be variant names")
            names.append(item.strip())
        return Arm(index, tuple(names), False)
    raise ExhaustError(f"unsupported pattern {pattern!r}")


def check_match(variants: Sequence[str], arms: Sequence[object]) -> ExhaustReport:
    if not variants:
        raise ExhaustError("variant list is empty")
    known = []
    for name in variants:
        if not isinstance(name, str) or not name.strip():
            raise ExhaustError("variant name is empty")
        clean = name.strip()
        if clean in known:
            raise ExhaustError(f"duplicate variant {clean}")
        known.append(clean)
    if not arms:
        return ExhaustReport(missing=list(known), unreachable=[])

    covered: set[str] = set()
    sealed = False
    missing_order = list(known)
    unreachable: list[int] = []
    for index, pattern in enumerate(arms):
        arm = _parse_arm(index, pattern)
        if sealed:
            unreachable.append(arm.index)
            continue
        if arm.wildcard:
            sealed = True
            covered.update(known)
            continue
        unknown = [name for name in arm.variants if name not in known]
        if unknown:
            raise ExhaustError(f"unknown variant {unknown[0]}")
        fresh = [name for name in arm.variants if name not in covered]
        if not fresh:
            unreachable.append(arm.index)
            continue
        for name in fresh:
            covered.add(name)
    missing = [name for name in missing_order if name not in covered]
    return ExhaustReport(missing, unreachable)


def _self_test() -> None:
    colors = ["Red", "Green", "Blue"]
    partial = check_match(colors, ["Red", "Green"])
    assert partial.missing == ["Blue"]
    assert partial.ok is False
    full = check_match(colors, ["Red", "Green", "Blue"])
    assert full.ok is True and full.missing == []
    wild = check_match(colors, ["Red", "_", "Blue"])
    assert wild.missing == []
    assert wild.unreachable == [2]
    dup = check_match(colors, ["Red", "Red", "Green", "Blue"])
    assert dup.unreachable == [1]
    or_pat = check_match(colors, [("Red", "Green"), "Blue"])
    assert or_pat.ok is True
    try:
        check_match(colors, ["Yellow"])
        raise AssertionError("unknown variant must fail")
    except ExhaustError:
        pass
    try:
        check_match([], ["_"])
        raise AssertionError("empty enum must fail")
    except ExhaustError:
        pass
    print("WHISP_039_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("exhaustiveness.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
