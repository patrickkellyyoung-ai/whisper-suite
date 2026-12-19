"""APEX v2.0 quickstart guide generator with a link checker (APEX2-116).

The guide is built from structured sections instead of hand-edited prose, so
its table of contents, step numbering and file references stay consistent:

* ``Section`` holds a title, a short intro and ordered ``Step`` objects. Each
  step can name a command and the project files it depends on.
* ``build_toc`` makes a slug-anchored table of contents.
* ``check_links`` verifies every referenced file exists under the project
  root, and returns the missing ones. ``render`` refuses to produce a guide
  with broken references unless the caller explicitly allows them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

_SLUG_STRIP = re.compile(r"[^a-z0-9\- ]")


class DocError(ValueError):
    """Raised for malformed sections or broken references."""


@dataclass(frozen=True)
class Step:
    text: str
    command: str | None = None
    files: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Section:
    title: str
    intro: str
    steps: tuple[Step, ...] = field(default_factory=tuple)


def slugify(title: str) -> str:
    slug = _SLUG_STRIP.sub("", title.strip().lower())
    return re.sub(r"\s+", "-", slug).strip("-")


def validate_sections(sections: Sequence[Section]) -> None:
    if not sections:
        raise DocError("a guide needs at least one section")
    slugs = [slugify(s.title) for s in sections]
    for s in sections:
        if not s.title.strip():
            raise DocError("every section needs a title")
        if not s.steps:
            raise DocError(f"section {s.title!r} has no steps")
    if len(set(slugs)) != len(slugs):
        raise DocError("section titles must produce unique anchors")


def build_toc(sections: Sequence[Section]) -> str:
    lines = ["## Contents", ""]
    for s in sections:
        lines.append(f"- [{s.title}](#{slugify(s.title)})")
    return "\n".join(lines)


def check_links(sections: Sequence[Section], root: Path) -> list[str]:
    """Return referenced project files that do not exist under ``root``."""
    missing: list[str] = []
    for section in sections:
        for step in section.steps:
            for rel in step.files:
                if not (root / rel).exists():
                    missing.append(rel)
    return sorted(set(missing))


def _render_step(number: int, step: Step) -> str:
    parts = [f"{number}. {step.text}"]
    if step.command:
        parts.append(f"   ```\n   {step.command}\n   ```")
    if step.files:
        refs = ", ".join(f"`{f}`" for f in step.files)
        parts.append(f"   Files: {refs}")
    return "\n".join(parts)


def render(sections: Sequence[Section], title: str, root: Path,
           allow_broken: bool = False) -> str:
    validate_sections(sections)
    missing = check_links(sections, root)
    if missing and not allow_broken:
        raise DocError("broken file references: " + ", ".join(missing))
    out = [f"# {title}", "", build_toc(sections), ""]
    for section in sections:
        out.append(f"## {section.title}")
        out.append("")
        out.append(section.intro.strip())
        out.append("")
        for i, step in enumerate(section.steps, start=1):
            out.append(_render_step(i, step))
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def word_count(markdown: str) -> int:
    return len(re.findall(r"\w+", markdown))
