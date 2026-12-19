"""WHISP-219: Type aliases, newtypes & union narrowing (Int | String)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable


@dataclass(frozen=True)
class UnionType:
    members: FrozenSet[str]

    @classmethod
    def of(cls, *types: str) -> "UnionType":
        return cls(frozenset(types))

    def narrow(self, target_type: str) -> str:
        if target_type not in self.members:
            raise TypeError(f"Cannot narrow {sorted(self.members)} to '{target_type}'")
        return target_type

    def exclude(self, excluded_type: str) -> "UnionType | str":
        remaining = self.members - {excluded_type}
        if not remaining:
            raise TypeError(f"Union {sorted(self.members)} exhausted after excluding '{excluded_type}'")
        if len(remaining) == 1:
            return next(iter(remaining))
        return UnionType(remaining)


class TypeAliasRegistry:
    """Resolves `alias Name = TargetType` chains and newtypes."""

    def __init__(self) -> None:
        self._aliases: Dict[str, str | UnionType] = {}

    def register_alias(self, name: str, target: str | UnionType) -> None:
        self._aliases[name] = target

    def resolve(self, name: str) -> str | UnionType:
        seen = set()
        cur: str | UnionType = name
        while isinstance(cur, str) and cur in self._aliases:
            if cur in seen:
                raise ValueError(f"Cyclic type alias detected: {cur}")
            seen.add(cur)
            cur = self._aliases[cur]
        return cur

    def narrow_in_branch(self, var_type: str | UnionType, matched_type: str) -> str:
        resolved = self.resolve(var_type) if isinstance(var_type, str) else var_type
        if isinstance(resolved, UnionType):
            return resolved.narrow(matched_type)
        if resolved == matched_type:
            return matched_type
        raise TypeError(f"Type '{resolved}' cannot be narrowed to '{matched_type}'")
