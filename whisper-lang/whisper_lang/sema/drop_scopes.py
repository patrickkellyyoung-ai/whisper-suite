"""WHISP-042: Deterministic resource cleanup (drop scope) insertion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class DropOp:
    var_name: str
    reason: str  # "scope_exit" | "early_return" | "error_unwind"


@dataclass
class DropScope:
    owned_vars: List[str] = field(default_factory=list)
    moved_vars: set[str] = field(default_factory=set)
    dropped_vars: set[str] = field(default_factory=set)


class DropScopePlanner:
    """Inserts deterministic LIFO scope-exit cleanup points for owned handles."""

    def __init__(self) -> None:
        self._scopes: List[DropScope] = []

    def enter_scope(self) -> None:
        self._scopes.append(DropScope())

    def register_owned(self, var_name: str) -> None:
        if not self._scopes:
            raise RuntimeError("No active scope")
        self._scopes[-1].owned_vars.append(var_name)

    def mark_moved(self, var_name: str) -> None:
        for sc in reversed(self._scopes):
            if var_name in sc.owned_vars:
                sc.moved_vars.add(var_name)
                return

    def exit_scope(self, reason: str = "scope_exit") -> List[DropOp]:
        if not self._scopes:
            raise RuntimeError("No active scope")
        sc = self._scopes.pop()
        drops: List[DropOp] = []
        for var in reversed(sc.owned_vars):
            if var not in sc.moved_vars and var not in sc.dropped_vars:
                sc.dropped_vars.add(var)
                drops.append(DropOp(var_name=var, reason=reason))
        return drops

    def unwind_all(self, reason: str = "error_unwind") -> List[DropOp]:
        drops: List[DropOp] = []
        while self._scopes:
            drops.extend(self.exit_scope(reason=reason))
        return drops
