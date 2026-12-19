"""Source-level macro/template expansion for `@derive(Json, Eq, Debug, Clone)` in Whisper (.wh)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Sequence


_DERIVE_BLOCK_RE = re.compile(
    r"@derive\((?P<traits>[^)]+)\)\s*type\s+(?P<name>[A-Za-z_]\w*)\s*\{(?P<body>[^}]*)\}",
    re.MULTILINE | re.DOTALL,
)
_FIELD_RE = re.compile(r"([A-Za-z_]\w*)\s*:\s*([A-Za-z_][\w<>,\s]*)")

SUPPORTED_TRAITS = ("Json", "Eq", "Debug", "Clone")


@dataclass(frozen=True)
class StructField:
    name: str
    type_name: str


@dataclass(frozen=True)
class StructDef:
    name: str
    fields: List[StructField]
    derives: List[str]


def parse_derive_structs(source: str) -> List[StructDef]:
    """Parse `@derive(...) type Name { ... }` definitions from Whisper source."""
    structs: List[StructDef] = []
    for m in _DERIVE_BLOCK_RE.finditer(source):
        traits = [t.strip() for t in m.group("traits").split(",") if t.strip()]
        for t in traits:
            if t not in SUPPORTED_TRAITS:
                raise ValueError(f"Unsupported @derive trait: {t!r}")
        fields: List[StructField] = []
        for raw_line in m.group("body").splitlines():
            line = raw_line.strip().rstrip(",")
            if not line:
                continue
            fm = _FIELD_RE.match(line)
            if fm:
                fields.append(StructField(name=fm.group(1), type_name=fm.group(2).strip()))
        structs.append(StructDef(name=m.group("name"), fields=fields, derives=traits))
    return structs


def generate_derive_code(sdef: StructDef) -> str:
    """Generate Whisper helper functions for each derived trait on `sdef`."""
    blocks: List[str] = []
    name = sdef.name

    if "Eq" in sdef.derives:
        checks = " && ".join(f"a.{f.name} == b.{f.name}" for f in sdef.fields) or "true"
        blocks.append(f"fn {name}_eq(a: {name}, b: {name}) -> bool {{\n  return {checks}\n}}")

    if "Clone" in sdef.derives:
        inits = ", ".join(f"{f.name}: self.{f.name}" for f in sdef.fields)
        blocks.append(f"fn {name}_clone(self: {name}) -> {name} {{\n  return {name} {{ {inits} }}\n}}")

    if "Debug" in sdef.derives:
        parts = ", ".join(f'"{f.name}=" + str(self.{f.name})' for f in sdef.fields)
        expr = f'"{name}(" + {parts} + ")"' if parts else f'"{name}()"'
        blocks.append(f"fn {name}_debug(self: {name}) -> str {{\n  return {expr}\n}}")

    if "Json" in sdef.derives:
        kv = ", ".join(f'"{f.name}": self.{f.name}' for f in sdef.fields)
        blocks.append(f"fn {name}_to_json(self: {name}) -> str {{\n  return json_encode({{ {kv} }})\n}}")
        from_inits = ", ".join(f'{f.name}: data["{f.name}"]' for f in sdef.fields)
        blocks.append(
            f"fn {name}_from_json(raw: str) -> {name} {{\n  let data = json_decode(raw)\n  return {name} {{ {from_inits} }}\n}}"
        )

    return "\n\n".join(blocks)


def expand_derives(source: str) -> str:
    """Expand all `@derive(...)` struct annotations in `source`."""
    structs = parse_derive_structs(source)
    if not structs:
        return source
    generated = "\n\n".join(generate_derive_code(s) for s in structs)
    return source.rstrip() + "\n\n// --- @derive expanded ---\n" + generated + "\n"


def derive_runtime_roundtrip(sdef: StructDef, instance: Dict[str, object]) -> Dict[str, object]:
    """Execute runtime Json/Eq/Debug/Clone semantics for a StructDef instance."""
    out: Dict[str, object] = {}
    if "Clone" in sdef.derives:
        out["cloned"] = dict(instance)
    if "Eq" in sdef.derives:
        out["eq_self"] = all(instance.get(f.name) == instance.get(f.name) for f in sdef.fields)
    if "Debug" in sdef.derives:
        inner = ", ".join(f"{f.name}={instance.get(f.name)!r}" for f in sdef.fields)
        out["debug"] = f"{sdef.name}({inner})"
    if "Json" in sdef.derives:
        encoded = json.dumps({f.name: instance.get(f.name) for f in sdef.fields})
        decoded = json.loads(encoded)
        out["json"] = encoded
        out["roundtrip"] = decoded
    return out
