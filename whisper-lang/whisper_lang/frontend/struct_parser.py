"""WHISP-020: Structs (`type`) & methods (`impl`) parser."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass(frozen=True)
class FieldDecl:
    name: str
    type_name: str


@dataclass(frozen=True)
class MethodDecl:
    name: str
    params: List[str]
    return_type: Optional[str]
    body_lines: List[str]


@dataclass
class StructDecl:
    name: str
    fields: List[FieldDecl] = field(default_factory=list)
    methods: List[MethodDecl] = field(default_factory=list)


_TYPE_HDR = re.compile(r"^type\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*$")
_FIELD_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z_][A-Za-z0-9_\[\]]*)$")
_IMPL_HDR = re.compile(r"^impl\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*$")
_FN_HDR = re.compile(
    r"^fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)(?:\s*->\s*([A-Za-z_][A-Za-z0-9_\[\]]*))?\s*:\s*$"
)


def parse_struct_and_impl(source: str) -> dict[str, StructDecl]:
    """Parse `type Name:` field blocks and `impl Name:` method blocks."""
    structs: dict[str, StructDecl] = {}
    lines = source.splitlines()
    i = 0
    n = len(lines)

    while i < n:
        raw = lines[i]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue

        m_type = _TYPE_HDR.match(stripped)
        if m_type:
            name = m_type.group(1)
            sd = structs.setdefault(name, StructDecl(name=name))
            i += 1
            while i < n and (lines[i].startswith("    ") or lines[i].startswith("\t") or not lines[i].strip()):
                f_line = lines[i].strip()
                if f_line and not f_line.startswith("#"):
                    mf = _FIELD_RE.match(f_line)
                    if not mf:
                        raise SyntaxError(f"Invalid field in type {name}: {f_line!r}")
                    sd.fields.append(FieldDecl(name=mf.group(1), type_name=mf.group(2)))
                i += 1
            continue

        m_impl = _IMPL_HDR.match(stripped)
        if m_impl:
            name = m_impl.group(1)
            sd = structs.setdefault(name, StructDecl(name=name))
            i += 1
            while i < n and (lines[i].startswith("    ") or lines[i].startswith("\t") or not lines[i].strip()):
                m_line = lines[i].strip()
                if not m_line or m_line.startswith("#"):
                    i += 1
                    continue
                mfn = _FN_HDR.match(m_line)
                if not mfn:
                    raise SyntaxError(f"Invalid method header in impl {name}: {m_line!r}")
                fn_name, params_raw, ret_ty = mfn.groups()
                params = [p.strip() for p in params_raw.split(",") if p.strip()]
                body: List[str] = []
                i += 1
                while i < n and (lines[i].startswith("        ") or lines[i].startswith("\t\t") or not lines[i].strip()):
                    if lines[i].strip():
                        body.append(lines[i].strip())
                    i += 1
                sd.methods.append(MethodDecl(name=fn_name, params=params, return_type=ret_ty, body_lines=body))
            continue

        raise SyntaxError(f"Unexpected top-level line: {stripped!r}")

    return structs
