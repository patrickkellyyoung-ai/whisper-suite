"""WHISP-022: Traits, impls & generic type parameters parser for Whisper (.wh)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Union


@dataclass(frozen=True)
class TypeParam:
    """Generic type parameter with optional bounds."""
    name: str
    bounds: List[str] = field(default_factory=list)  # e.g., ["Clone", "Debug"]


@dataclass(frozen=True)
class TraitMethod:
    """Method signature in a trait definition."""
    name: str
    params: List[str]  # "name: Type" strings
    return_type: Optional[str]
    is_async: bool = False
    is_static: bool = False


@dataclass(frozen=True)
class TraitDecl:
    """Trait declaration with optional generic parameters."""
    name: str
    type_params: List[TypeParam] = field(default_factory=list)
    methods: List[TraitMethod] = field(default_factory=list)
    supertraits: List[str] = field(default_factory=list)  # trait bounds


@dataclass(frozen=True)
class ImplDecl:
    """Implementation block for a trait on a type."""
    trait_name: str
    type_name: str
    type_args: List[str] = field(default_factory=list)  # concrete type args
    methods: List[str] = field(default_factory=list)  # method bodies as strings


@dataclass(frozen=True)
class GenericType:
    """Generic type application: Type<T1, T2>."""
    base: str
    args: List[str]


# Type reference that can be generic
TypeRef = Union[str, GenericType]


# Regex patterns
_TRAIT_HDR = re.compile(
    r"^trait\s+([A-Za-z_][A-Za-z0-9_]*)"
    r"(?:\s*<([^>]+)>)?"  # optional <T, U: Bound>
    r"(?:\s*:\s*([^:]+))?"  # optional : Supertrait1 + Supertrait2
    r"\s*:\s*$"
)

_IMPL_HDR = re.compile(
    r"^impl\s+(?:<([^>]+)>\s*)?"  # optional <T, U>
    r"([A-Za-z_][A-Za-z0-9_]*)"  # trait name
    r"\s+for\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)"  # type name
    r"(?:\s*<([^>]+)>)?"  # optional <Concrete1, Concrete2>
    r"\s*:\s*$"
)

_FN_SIG = re.compile(
    r"^(?:async\s+)?(?:static\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)"
    r"\s*\(([^)]*)\)"
    r"(?:\s*->\s*(.+))?"
    r"\s*$"
)

_TYPE_PARAM = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*([^,\s]+(?:\s*\+\s*[^,\s]+)*))?")


def _parse_type_params(param_str: str) -> List[TypeParam]:
    """Parse generic type parameter list: T, U: Bound1 + Bound2."""
    params = []
    for part in param_str.split(","):
        part = part.strip()
        if not part:
            continue
        m = _TYPE_PARAM.match(part)
        if not m:
            raise SyntaxError(f"Invalid type parameter: {part!r}")
        name = m.group(1)
        bounds = [b.strip() for b in m.group(2).split("+")] if m.group(2) else []
        params.append(TypeParam(name=name, bounds=bounds))
    return params


def _parse_method_sig(sig: str) -> TraitMethod:
    """Parse a method signature: async fn name(a: A, b: B) -> Ret."""
    m = _FN_SIG.match(sig.strip())
    if not m:
        raise SyntaxError(f"Invalid method signature: {sig!r}")
    name = m.group(1)
    params_raw = m.group(2).strip()
    return_type = m.group(3).strip() if m.group(3) else None
    is_async = sig.strip().startswith("async")
    is_static = "static" in sig.strip().split()[:2]
    
    params = []
    if params_raw:
        for p in params_raw.split(","):
            p = p.strip()
            if p:
                params.append(p)
    
    return TraitMethod(
        name=name,
        params=params,
        return_type=return_type,
        is_async=is_async,
        is_static=is_static,
    )


def parse_trait(source: str) -> TraitDecl:
    """Parse a trait declaration with optional generics and supertraits."""
    lines = [ln.rstrip() for ln in source.splitlines()]
    if not lines:
        raise SyntaxError("Empty trait source")
    
    # Parse header
    header = lines[0].strip()
    m = _TRAIT_HDR.match(header)
    if not m:
        raise SyntaxError(f"Invalid trait header: {header!r}")
    
    name = m.group(1)
    type_params = _parse_type_params(m.group(2)) if m.group(2) else []
    supertraits = [s.strip() for s in m.group(3).split("+")] if m.group(3) else []
    
    # Parse body
    methods: List[TraitMethod] = []
    i = 1
    n = len(lines)
    
    while i < n:
        line = lines[i]
        stripped = line.strip()
        
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        
        # Check indentation (must be indented)
        if not (line.startswith("    ") or line.startswith("\t")):
            raise SyntaxError(f"Trait method must be indented: {line!r}")
        
        method = _parse_method_sig(stripped)
        methods.append(method)
        i += 1
    
    return TraitDecl(
        name=name,
        type_params=type_params,
        methods=methods,
        supertraits=supertraits,
    )


def parse_impl(source: str) -> ImplDecl:
    """Parse an impl block: impl<T> Trait for Type<Concrete> { ... }."""
    lines = [ln.rstrip() for ln in source.splitlines()]
    if not lines:
        raise SyntaxError("Empty impl source")
    
    # Parse header
    header = lines[0].strip()
    m = _IMPL_HDR.match(header)
    if not m:
        raise SyntaxError(f"Invalid impl header: {header!r}")
    
    # m.group(1) = impl type params, m.group(2) = trait name, m.group(3) = type name, m.group(4) = type args
    impl_type_params = _parse_type_params(m.group(1)) if m.group(1) else []
    trait_name = m.group(2)
    type_name = m.group(3)
    type_args = [a.strip() for a in m.group(4).split(",")] if m.group(4) else []
    
    # Parse body - collect method signatures (lines starting with fn)
    methods: List[str] = []
    i = 1
    n = len(lines)
    
    while i < n:
        line = lines[i]
        stripped = line.strip()
        
        if not stripped or stripped.startswith("#"):
            i += 1
            continue
        
        if not (line.startswith("    ") or line.startswith("\t")):
            raise SyntaxError(f"Impl method must be indented: {line!r}")
        
        # Only collect method signatures (fn lines), skip body lines
        if stripped.startswith("fn ") or stripped.startswith("async fn ") or stripped.startswith("static fn "):
            methods.append(stripped)
        i += 1
    
    return ImplDecl(
        trait_name=trait_name,
        type_name=type_name,
        type_args=type_args,
        methods=methods,
    )


def parse_generic_type(type_str: str) -> TypeRef:
    """Parse a type reference that may be generic: Type<T, U>."""
    type_str = type_str.strip()
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*<(.+)>$", type_str)
    if m:
        base = m.group(1)
        inner = m.group(2).strip()
        depth = 0
        for char in inner:
            if char == "<":
                depth += 1
            elif char == ">":
                depth -= 1
                if depth < 0:
                    raise SyntaxError(f"Unbalanced generic type arguments: {type_str!r}")
        if depth != 0:
            raise SyntaxError(f"Unbalanced generic type arguments: {type_str!r}")
        args = [a.strip() for a in _split_top_level(inner)]
        if not inner or any(not arg for arg in args) or inner.endswith(","):
            raise SyntaxError(f"Empty generic type argument: {type_str!r}")
        return GenericType(base=base, args=args)
    if "<" in type_str or ">" in type_str:
        raise SyntaxError(f"Malformed generic type: {type_str!r}")
    return type_str


def _split_top_level(text: str) -> List[str]:
    """Split by comma at top level (respecting nested brackets)."""
    parts: List[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch in "<([{":
            depth += 1
        elif ch in ">)]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(text[start:idx].strip())
            start = idx + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def parse_all(source: str) -> dict:
    """Parse a source file containing multiple trait/impl declarations."""
    # Split into top-level blocks
    blocks = []
    current = []
    indent_stack = [0]
    
    for line in source.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            if current:
                current.append(line)
            continue
        
        # Detect top-level declarations
        if (stripped.startswith("trait ") or stripped.startswith("impl ")) and not (line.startswith("    ") or line.startswith("\t")):
            if current:
                blocks.append("\n".join(current))
            current = [line]
        else:
            current.append(line)
    
    if current:
        blocks.append("\n".join(current))
    
    traits: List[TraitDecl] = []
    impls: List[ImplDecl] = []
    
    for block in blocks:
        stripped = block.strip()
        if stripped.startswith("trait "):
            traits.append(parse_trait(block))
        elif stripped.startswith("impl "):
            impls.append(parse_impl(block))
    
    return {"traits": traits, "impls": impls}


# Test when run directly
def main() -> int:
    # Test trait with generics and bounds
    trait_src = '''trait Iterator<T>:
    fn next(self) -> Option<T>
    fn size_hint(self) -> (usize, usize)
'''
    trait = parse_trait(trait_src)
    assert trait.name == "Iterator"
    assert len(trait.type_params) == 1
    assert trait.type_params[0].name == "T"
    assert trait.type_params[0].bounds == []
    assert len(trait.methods) == 2
    assert trait.methods[0].name == "next"
    assert trait.methods[0].return_type == "Option<T>"
    
    # Test trait with bounds
    trait2_src = '''trait Clone: Copy:
    fn clone(self) -> Self
'''
    trait2 = parse_trait(trait2_src)
    assert trait2.name == "Clone"
    assert "Copy" in trait2.supertraits
    
    # Test impl
    impl_src = '''impl Iterator for Vec<T>:
    fn next(self) -> Option<T>:
        if self.is_empty():
            return None
        return Some(self.remove(0))
'''
    impl = parse_impl(impl_src)
    assert impl.trait_name == "Iterator"
    assert impl.type_name == "Vec"
    assert impl.type_args == ["T"]
    assert len(impl.methods) == 1
    
    # Test generic type parsing
    gt = parse_generic_type("Vec<T>")
    assert isinstance(gt, GenericType)
    assert gt.base == "Vec"
    assert gt.args == ["T"]
    
    gt2 = parse_generic_type("HashMap<K, V>")
    assert isinstance(gt2, GenericType)
    assert gt2.base == "HashMap"
    assert gt2.args == ["K", "V"]
    
    # Test parse_all
    multi = '''trait Display:
    fn fmt(self) -> String

impl Display for Int:
    fn fmt(self) -> String:
        return self.to_string()
'''
    result = parse_all(multi)
    assert len(result["traits"]) == 1
    assert len(result["impls"]) == 1
    
    print("WHISP_022_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
