"""Enums & pattern matching (match) parser for Whisper (.wh)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Union


@dataclass(frozen=True)
class EnumVariant:
    name: str
    fields: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class EnumDecl:
    name: str
    variants: List[EnumVariant] = field(default_factory=list)


@dataclass(frozen=True)
class WildcardPattern:
    pass


@dataclass(frozen=True)
class LiteralPattern:
    value: str


@dataclass(frozen=True)
class BindingPattern:
    name: str


@dataclass(frozen=True)
class VariantPattern:
    variant: str
    args: List["Pattern"] = field(default_factory=list)


Pattern = Union[WildcardPattern, LiteralPattern, BindingPattern, VariantPattern]


@dataclass(frozen=True)
class MatchArm:
    pattern: Pattern
    guard: Optional[str]
    body: str


@dataclass(frozen=True)
class MatchExpr:
    subject: str
    arms: List[MatchArm] = field(default_factory=list)


def parse_pattern(raw: str) -> Pattern:
    """Parse a pattern: wildcard `_`, literal, binding, or nested `Variant(p1, p2)`."""
    s = raw.strip()
    if s == "_":
        return WildcardPattern()
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")) or s.isdigit() or s in ("true", "false", "none"):
        return LiteralPattern(s)
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\((.*)\)$", s)
    if m:
        vname = m.group(1)
        inner = m.group(2).strip()
        args = [parse_pattern(p) for p in _split_top_level(inner)] if inner else []
        return VariantPattern(variant=vname, args=args)
    return BindingPattern(name=s)


def _split_top_level(text: str) -> List[str]:
    parts: List[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(text[start:idx].strip())
            start = idx + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def parse_enum(source: str) -> EnumDecl:
    """Parse an algebraic enum declaration."""
    lines = [ln.strip() for ln in source.splitlines() if ln.strip()]
    header = lines[0]
    m = re.match(r"^enum\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*$", header)
    if not m:
        raise SyntaxError(f"Invalid enum header: {header}")
    variants: List[EnumVariant] = []
    for ln in lines[1:]:
        vm = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\((.*)\))?$", ln)
        if not vm:
            raise SyntaxError(f"Invalid enum variant: {ln}")
        fields = [f.strip() for f in vm.group(2).split(",") if f.strip()] if vm.group(2) else []
        variants.append(EnumVariant(name=vm.group(1), fields=fields))
    return EnumDecl(name=m.group(1), variants=variants)


def parse_match(source: str) -> MatchExpr:
    """Parse a `match <subject>:` expression with pattern arms and optional `if` guards."""
    lines = [ln.strip() for ln in source.splitlines() if ln.strip()]
    m = re.match(r"^match\s+(.+?)\s*:\s*$", lines[0])
    if not m:
        raise SyntaxError(f"Invalid match header: {lines[0]}")
    subject = m.group(1)
    arms: List[MatchArm] = []
    for ln in lines[1:]:
        if "=>" not in ln:
            raise SyntaxError(f"Expected '=>' in match arm: {ln}")
        lhs, body = ln.split("=>", 1)
        lhs = lhs.strip()
        guard: Optional[str] = None
        gm = re.match(r"^(.+?)\s+if\s+(.+)$", lhs)
        if gm:
            lhs = gm.group(1).strip()
            guard = gm.group(2).strip()
        arms.append(MatchArm(pattern=parse_pattern(lhs), guard=guard, body=body.strip()))
    return MatchExpr(subject=subject, arms=arms)
