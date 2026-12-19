"""Tagged union narrowing checker for Whisper (.wh)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


class UnionTypeError(TypeError):
    """Raised when an un-narrowed union or mismatched variant is accessed."""


@dataclass(frozen=True)
class TaggedUnion:
    name: str
    variants: Dict[str, str]


class UnionNarrowingChecker:
    """Validates that tagged unions are narrowed inside match branches before payload access."""

    def require_narrowed(
        self,
        var_name: str,
        union: TaggedUnion,
        required_variant: str,
        narrowed_to: Optional[str] = None,
    ) -> str:
        if required_variant not in union.variants:
            raise UnionTypeError(
                f"Unknown variant '{required_variant}' on union '{union.name}'"
            )
        if narrowed_to is None:
            raise UnionTypeError(
                f"Cannot access '{var_name}' as '{required_variant}' on un-narrowed union '{union.name}'"
            )
        if narrowed_to != required_variant:
            raise UnionTypeError(
                f"Union '{var_name}' is narrowed to '{narrowed_to}', not '{required_variant}'"
            )
        return union.variants[required_variant]
