"""Parse userscript headers without executing JavaScript or inventing grants."""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .userscript import UserscriptMetadata

_OPEN = "// ==UserScript=="
_CLOSE = "// ==/UserScript=="
_DIRECTIVE = re.compile(r"^//\s*@([A-Za-z][A-Za-z0-9_:-]*)(?:\s+(.*))?$")
_SINGLE = {"name", "namespace", "version", "description", "run-at"}
_FLAGS = {"noframes", "unwrap"}


class MetadataError(ValueError):
    """A header is absent, malformed, or ambiguous."""


@dataclass(frozen=True)
class ParsedMetadata:
    entries: tuple[tuple[str, str], ...]

    def get_all(self, key: str) -> tuple[str, ...]:
        return tuple(value for name, value in self.entries if name == key)

    def get(self, key: str, default: str = "") -> str:
        values = self.get_all(key)
        if len(values) > 1:
            raise MetadataError(f"@{key} has multiple values; use get_all")
        return values[0] if values else default

    def to_metadata(self) -> UserscriptMetadata:
        return UserscriptMetadata(
            name=self.get("name"),
            namespace=self.get("namespace"),
            version=self.get("version"),
            description=self.get("description"),
            matches=list(self.get_all("match")),
            grants=list(self.get_all("grant")),
            run_at=self.get("run-at", "document-idle"),
        )


def parse_userscript_header(source: str) -> ParsedMetadata:
    """Parse one leading comment header; preserve repeatable and unknown keys."""
    entries: list[tuple[str, str]] = []
    started = closed = False
    for number, raw in enumerate(source.removeprefix("\ufeff").splitlines(), 1):
        line = raw.strip()
        if line == _OPEN:
            if started:
                raise MetadataError(f"line {number}: duplicate userscript header")
            started = True
            continue
        if not started:
            if line == _CLOSE:
                raise MetadataError(f"line {number}: header closes before opening")
            if line and not line.startswith("//"):
                raise MetadataError("userscript header must precede executable code")
            continue
        if closed:
            continue
        if line == _CLOSE:
            closed = True
            continue
        if not line:
            continue
        if not line.startswith("//"):
            raise MetadataError(f"line {number}: header must contain line comments")
        match = _DIRECTIVE.fullmatch(line)
        if match is None:
            if line[2:].lstrip().startswith("@"):
                raise MetadataError(f"line {number}: malformed metadata directive")
            continue
        key, value = match.group(1), (match.group(2) or "").strip()
        if not value and key not in _FLAGS:
            raise MetadataError(f"line {number}: @{key} requires a value")
        if key in _SINGLE and any(name == key for name, _ in entries):
            raise MetadataError(f"line {number}: duplicate @{key}")
        entries.append((key, value))
    if not started:
        raise MetadataError("missing userscript header")
    if not closed:
        raise MetadataError("unterminated userscript header")
    parsed = ParsedMetadata(tuple(entries))
    if not parsed.get("name"):
        raise MetadataError("userscript header requires @name")
    return parsed


def parse_userscript_file(path: str | Path) -> ParsedMetadata:
    return parse_userscript_header(Path(path).read_text(encoding="utf-8-sig"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(parse_userscript_file(args.file).entries, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
