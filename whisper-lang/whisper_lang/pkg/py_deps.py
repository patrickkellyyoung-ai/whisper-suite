"""WHISP-399: ``whisper pkg py-add`` - [python-dependencies] management.

Reads and edits the ``[python-dependencies]`` table in a project's
``whisper.toml`` (the table consumed by ``pyimport`` at runtime),
preserving the rest of the manifest byte-for-byte:

>>> add_python_dependency(root, "requests[security]>=2.28,<3")
... list_python_dependencies(root)
[PyRequirement(name='requests', extras=('security',), specifier='>=2.28,<3', ...)]
>>> remove_python_dependency(root, "requests")

Storage is the dict-style table (``name = "specifier"``, quoted keys
when extras are present).  A legacy list-style section body (bare
quoted requirement strings) is normalized to dict style on edit.
Requirement parsing validates PEP 508-ish specs
(``name[extras]op version[, ...][; marker]``) and normalizes names
per PEP 503; garbage like ``--index-url`` flags is rejected outright.

CLI: ``python -m whisper_lang.pkg.py_deps py-add <root> <req...>``,
``py-remove <root> <name>``, ``py-list <root>``.
"""
from __future__ import annotations

import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Union

__all__ = [
    "PyRequirement", "PyDepsError", "parse_requirement", "normalize_name",
    "list_python_dependencies", "add_python_dependency",
    "remove_python_dependency", "main",
]

SECTION = "python-dependencies"
_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_REQ_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"\s*(?:\[(?P<extras>[^\]]*)\])?\s*(?P<rest>.*?)\s*$")
_SPEC_RE = re.compile(
    r"^(>=|<=|==|!=|~=|>|<|===)\s*([A-Za-z0-9.!+*\-]+)$")
_URL_RE = re.compile(r"^@\s*(\S+)$")
_SECTION_RE = re.compile(r"^\s*\[python-dependencies\]\s*(#.*)?$")
_HEADER_RE = re.compile(r"^\s*\[")
_KEYVAL_RE = re.compile(r'^\s*(?:"([^"]+)"|([A-Za-z0-9_.\-]+))\s*=\s*(.*)$')
_TOPLEVEL_RE = re.compile(r"^\s*python-dependencies\s*=")


class PyDepsError(ValueError):
    pass


def normalize_name(name: str) -> str:
    """PEP 503 normalized distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass(frozen=True)
class PyRequirement:
    name: str                        # PEP 503 normalized
    extras: tuple = ()
    specifier: str = ""              # e.g. ">=2.28,<3" ("" = any)
    url: str = ""
    marker: str = ""

    def __str__(self) -> str:
        out = self.name
        if self.extras:
            out += "[" + ",".join(self.extras) + "]"
        if self.url:
            out += f" @ {self.url}"
        elif self.specifier:
            out += self.specifier
        if self.marker:
            out += f"; {self.marker}"
        return out

    def toml_value(self) -> str:
        """Value stored on the right side of `name = "..."`."""
        return f"@ {self.url}" if self.url else self.specifier


def parse_requirement(text: str) -> PyRequirement:
    """Parse and validate one requirement string. Raises PyDepsError."""
    if not isinstance(text, str) or not text.strip():
        raise PyDepsError(f"empty requirement: {text!r}")
    raw = text.strip()
    if raw.startswith("-"):
        raise PyDepsError(f"requirement {text!r} looks like a pip flag, not a package")
    marker = ""
    if ";" in raw:
        raw, marker = raw.split(";", 1)
        raw, marker = raw.strip(), marker.strip()
        if not marker:
            raise PyDepsError(f"requirement {text!r} has an empty environment marker")
    m = _REQ_RE.match(raw)
    if not m or not _NAME_RE.match(m.group("name")):
        raise PyDepsError(f"cannot parse requirement name in {text!r}")
    name = normalize_name(m.group("name"))
    extras = ()
    if m.group("extras") is not None:
        parts = [p.strip().lower() for p in m.group("extras").split(",") if p.strip()]
        if not parts or any(not re.match(r"^[a-z0-9][a-z0-9._-]*$", p) for p in parts):
            raise PyDepsError(f"bad extras in requirement {text!r}")
        extras = tuple(sorted(set(parts)))
    rest = m.group("rest").strip()
    url = ""
    specifier = ""
    if rest:
        url_m = _URL_RE.match(rest)
        if url_m:
            url = url_m.group(1)
            if "://" not in url and not url.startswith("file:"):
                raise PyDepsError(f"bad direct URL in requirement {text!r}")
        else:
            clauses = []
            for clause in rest.split(","):
                clause = clause.strip()
                cm = _SPEC_RE.match(clause)
                if not cm:
                    raise PyDepsError(
                        f"bad version clause {clause!r} in requirement {text!r}")
                clauses.append(f"{cm.group(1)}{cm.group(2)}")
            specifier = ",".join(clauses)
    return PyRequirement(name, extras, specifier, url, marker)


def _requirement_from_entry(key: str, value: str) -> PyRequirement:
    """Rebuild a requirement from dict-style storage (key may carry
    extras; value is the specifier, or '@ url'). Markers cannot be
    stored in dict style, so they round-trip only via list style."""
    spec = value.strip()
    composed = f"{key}{spec}"
    return parse_requirement(composed)


def _manifest_path(root: Union[str, Path]) -> Path:
    p = Path(root)
    return p / "whisper.toml" if p.is_dir() or not p.name.endswith(".toml") else p


def _load_toml(path: Path) -> dict:
    if not path.is_file():
        raise PyDepsError(f"whisper.toml not found: {path}")
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise PyDepsError(f"invalid TOML in {path}: {exc}") from exc


def _requirements_from_data(data: dict) -> list:
    section = data.get(SECTION)
    if section is None:
        return []
    if isinstance(section, list):
        return [parse_requirement(str(x)) for x in section]
    if isinstance(section, dict):
        return [_requirement_from_entry(str(k), str(v)) for k, v in section.items()]
    raise PyDepsError(f"[{SECTION}] must be a table or list, got {type(section).__name__}")


def list_python_dependencies(root: Union[str, Path]) -> list:
    """All [python-dependencies] requirements of the project at `root`."""
    return _requirements_from_data(_load_toml(_manifest_path(root)))


# --------------------------------------------------------------------------
# textual editing (preserves everything outside the section verbatim)
# --------------------------------------------------------------------------
def _find_section(lines: list):
    """(header_idx, body_start, body_end_exclusive) or None."""
    for i, line in enumerate(lines):
        if _SECTION_RE.match(line):
            j = i + 1
            while j < len(lines) and not _HEADER_RE.match(lines[j]):
                j += 1
            return i, i + 1, j
    return None


def _key_line_name(line: str) -> Optional[str]:
    m = _KEYVAL_RE.match(line)
    if not m:
        return None
    return m.group(1) or m.group(2)


def _canonical_line(req: PyRequirement) -> str:
    key_name = req.name
    if req.extras:
        key_name = f"{req.name}[{','.join(req.extras)}]"
    key = key_name if re.match(r"^[A-Za-z0-9_.\-]+$", key_name) else f'"{key_name}"'
    value = req.toml_value()
    text = f'{key} = "{value}"'
    if req.marker:
        # dict style cannot carry markers; encode visibly as comment is
        # lossy, so refuse silent loss:
        raise PyDepsError(
            "environment markers cannot be stored in dict-style "
            "[python-dependencies]; use a plain specifier")
    return text


def _rewrite_section(lines: list, found, reqs: list) -> list:
    header, body_start, body_end = found
    body = [_canonical_line(r) for r in reqs]
    return lines[:header + 1] + body + lines[body_end:]


def _section_requirements(lines: list, found) -> list:
    header, body_start, body_end = found
    body = lines[body_start:body_end]
    nonblank = [l for l in body if l.strip() and not l.strip().startswith("#")]
    if nonblank and all(_key_line_name(l) is None for l in nonblank):
        # list style: bare quoted requirement strings
        text = "\n".join(nonblank)
        strings = re.findall(r'"([^"]+)"', text)
        return [parse_requirement(s) for s in strings]
    reqs = []
    for line in nonblank:
        m = _KEYVAL_RE.match(line)
        if not m:
            raise PyDepsError(f"unparsable line in [{SECTION}]: {line!r}")
        key = m.group(1) or m.group(2)
        val = m.group(3).strip()
        if val.startswith('"') and val.endswith('"'):
            val = val[1:-1]
        reqs.append(_requirement_from_entry(key, val))
    return reqs


def _drop_toplevel_key(lines: list) -> list:
    """Remove a top-level `python-dependencies = [...]` assignment
    (possibly spanning lines) so edits normalize to the table form."""
    out = []
    i = 0
    while i < len(lines):
        if _TOPLEVEL_RE.match(lines[i]) and not _HEADER_RE.match(lines[i]):
            # skip until brackets balance
            depth = lines[i].count("[") - lines[i].count("]")
            i += 1
            while depth > 0 and i < len(lines):
                depth += lines[i].count("[") - lines[i].count("]")
                i += 1
            continue
        out.append(lines[i])
        i += 1
    return out


def _edit(root: Union[str, Path], mutate) -> list:
    path = _manifest_path(root)
    data = _load_toml(path)  # validates TOML first
    current = _requirements_from_data(data)
    updated = mutate(list(current))
    lines = path.read_text(encoding="utf-8").splitlines()
    lines = _drop_toplevel_key(lines)
    found = _find_section(lines)
    if found is None:
        # append a fresh section at EOF
        if lines and lines[-1].strip():
            lines.append("")
        lines.append(f"[{SECTION}]")
        lines.extend(_canonical_line(r) for r in updated)
    else:
        lines = _rewrite_section(lines, found, updated)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # re-parse as proof the written file is valid TOML + requirements
    _requirements_from_data(_load_toml(path))
    return updated


def add_python_dependency(root: Union[str, Path], requirement: str) -> PyRequirement:
    """Add (or replace, by normalized name) a requirement. Returns it."""
    req = parse_requirement(requirement)
    if req.marker:
        raise PyDepsError(
            "environment markers cannot be stored in dict-style "
            "[python-dependencies]; use a plain specifier")

    def mutate(reqs):
        return [r for r in reqs if r.name != req.name] + [req]

    _edit(root, mutate)
    return req


def remove_python_dependency(root: Union[str, Path], name: str) -> PyRequirement:
    """Remove by (normalized) name. Raises PyDepsError if absent."""
    target = normalize_name(name)
    removed = []

    def mutate(reqs):
        kept = [r for r in reqs if r.name != target]
        if len(kept) == len(reqs):
            raise PyDepsError(f"no python-dependency named {name!r}")
        removed.append([r for r in reqs if r.name == target][0])
        return kept

    _edit(root, mutate)
    return removed[0]


# --------------------------------------------------------------------------
def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("py-add", "py-remove", "py-list"):
        print("usage: py_add <root> <req...>|py-remove <root> <name>|py-list <root>",
              file=sys.stderr)
        return 2
    action, rest = argv[0], argv[1:]
    try:
        if action == "py-add":
            if len(rest) < 2:
                print("usage: py-add <root> <requirement...>", file=sys.stderr)
                return 2
            for req_text in rest[1:]:
                req = add_python_dependency(rest[0], req_text)
                print(f"added {req}")
        elif action == "py-remove":
            if len(rest) != 2:
                print("usage: py-remove <root> <name>", file=sys.stderr)
                return 2
            print(f"removed {remove_python_dependency(rest[0], rest[1])}")
        else:
            if len(rest) != 1:
                print("usage: py-list <root>", file=sys.stderr)
                return 2
            for req in list_python_dependencies(rest[0]):
                print(req)
    except PyDepsError as exc:
        print(f"whisper pkg: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
