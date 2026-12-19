"""Release notes & CHANGELOG v2.0.0 generator for WhisperLang."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

CATEGORY_ORDER = (
    "Features",
    "Compiler & Self-Hosting",
    "Ecosystem & Tooling",
    "Fixes",
    "Security",
)


@dataclass(frozen=True)
class ChangelogEntry:
    category: str
    scope: str
    summary: str
    ticket_id: str = ""


def generate_changelog_v2(
    entries: Iterable[ChangelogEntry],
    version: str = "2.0.0",
    release_date: str = "2026-12-17",
) -> str:
    entry_list = list(entries)
    if not entry_list:
        raise ValueError("entries must not be empty")

    grouped: Dict[str, List[ChangelogEntry]] = {}
    for e in entry_list:
        if e.category not in CATEGORY_ORDER:
            raise ValueError(f"Unsupported category {e.category!r}; expected {CATEGORY_ORDER}")
        grouped.setdefault(e.category, []).append(e)

    lines: List[str] = [
        f"# WhisperLang v{version} Release Notes ({release_date})",
        "",
    ]
    for cat in CATEGORY_ORDER:
        items = grouped.get(cat)
        if not items:
            continue
        lines.append(f"## {cat}")
        for item in sorted(items, key=lambda x: (x.scope, x.ticket_id, x.summary)):
            ref = f" ({item.ticket_id})" if item.ticket_id else ""
            lines.append(f"- **{item.scope}**: {item.summary}{ref}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    entries = [
        ChangelogEntry("Compiler & Self-Hosting", "selfhost", "Bit-for-bit Stage-1 vs Stage-2 fixed-point verifier", "WHISP2-061-R2"),
        ChangelogEntry("Ecosystem & Tooling", "changelog", "Automated v2.0.0 release notes generator", "WHISP2-146-R2"),
        ChangelogEntry("Features", "generics", "Monomorphized generic functions and trait bounds"),
    ]
    md = generate_changelog_v2(entries, version="2.0.0", release_date="2026-12-17")
    assert "# WhisperLang v2.0.0 Release Notes (2026-12-17)" in md
    assert "## Features" in md
    assert "## Compiler & Self-Hosting" in md
    assert "## Ecosystem & Tooling" in md
    assert "**selfhost**: Bit-for-bit Stage-1 vs Stage-2 fixed-point verifier (WHISP2-061-R2)" in md

    print("PASS: WHISP2-146-R2 changelog_v2 verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
