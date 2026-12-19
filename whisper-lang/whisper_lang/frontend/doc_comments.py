"""WHISP-233: Doc-comment AST attachment (`///` & module `//!`).

Documentation comments attach to the declaration that follows them, which
is what LSP hover and ``whisper doc`` render. The rules here mirror the
Rust conventions Whisper follows, stated plainly so they can be tested
exactly:

  * ``//!`` module documentation is only valid at the head of the file,
    before any declaration. A ``//!`` block after code is an error, never
    silently attached to whatever follows it.
  * A run of consecutive ``///`` lines attaches to the next declaration
    (``fn``, ``struct``, ``enum``, ``trait``, ``type`` - optionally
    ``pub``). Blank lines between the doc block and its declaration break
    the attachment; the block becomes an orphan and is reported as one.
  * ``////`` (four slashes) is an ordinary comment, not documentation.
  * Doc text strips the ``///`` marker and one optional following space;
    leading/trailing blank doc lines are trimmed, interior lines verbatim.
  * Nothing is invented: declarations without doc blocks get no entry,
    and doc blocks without declarations are listed as orphans.

Attachment works two ways: scan source text directly
(:func:`attach_from_source`), or attach pre-parsed doc blocks to an AST
declaration list by line position (:func:`attach_to_declarations`) when
the parser has already run - the second is what the frontend uses so the
doc attachment and the AST can never disagree about names.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DECL_KINDS = ("fn", "struct", "enum", "trait", "type")
_DECL_RE = re.compile(
    r"^(?P<indent>\s*)(?:pub\s+)?(?P<kind>fn|struct|enum|trait|type)\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
)


@dataclass(frozen=True)
class DocBlock:
    start_line: int  # 1-based first doc line
    end_line: int  # 1-based last doc line
    text: str
    kind: str  # "item" (///) or "module" (//!)


@dataclass(frozen=True)
class DocAttach:
    name: str
    kind: str
    doc: str
    decl_line: int
    doc_start_line: int

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "doc": self.doc,
            "decl_line": self.decl_line,
            "doc_start_line": self.doc_start_line,
        }


@dataclass
class AttachResult:
    module_doc: Optional[str] = None
    attached: List[DocAttach] = field(default_factory=list)
    orphans: List[DocBlock] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def doc_for(self, name: str) -> Optional[str]:
        for entry in self.attached:
            if entry.name == name:
                return entry.doc
        return None

    def to_dict(self) -> Dict:
        return {
            "module_doc": self.module_doc,
            "attached": [a.to_dict() for a in self.attached],
            "orphans": [
                {"start_line": o.start_line, "end_line": o.end_line, "text": o.text, "kind": o.kind}
                for o in self.orphans
            ],
            "errors": list(self.errors),
        }


def _doc_text(raw_lines: Sequence[str], marker: str) -> str:
    cleaned = []
    for raw in raw_lines:
        stripped = raw.lstrip()
        text = stripped[len(marker):]
        if text.startswith(" "):
            text = text[1:]
        cleaned.append(text.rstrip())
    while cleaned and cleaned[0] == "":
        cleaned.pop(0)
    while cleaned and cleaned[-1] == "":
        cleaned.pop()
    return "\n".join(cleaned)


def scan_doc_blocks(source: str) -> Tuple[List[DocBlock], List[str]]:
    """Split source into doc blocks. Returns (blocks, errors) with positions."""
    lines = source.splitlines()
    blocks: List[DocBlock] = []
    errors: List[str] = []
    seen_code = False
    i = 0
    while i < len(lines):
        stripped = lines[i].lstrip()
        if stripped.startswith("//!"):
            start = i
            collected = []
            while i < len(lines) and lines[i].lstrip().startswith("//!"):
                collected.append(lines[i])
                i += 1
            block = DocBlock(start + 1, i, _doc_text(collected, "//!"), "module")
            blocks.append(block)
            if seen_code:
                errors.append(
                    f"line {start + 1}: module doc comment (//!) after declarations; "
                    "module docs must precede any declaration"
                )
            continue
        if stripped.startswith("///") and not stripped.startswith("////"):
            start = i
            collected = []
            while i < len(lines):
                current = lines[i].lstrip()
                if current.startswith("///") and not current.startswith("////"):
                    collected.append(lines[i])
                    i += 1
                else:
                    break
            blocks.append(DocBlock(start + 1, i, _doc_text(collected, "///"), "item"))
            continue
        if stripped and not stripped.startswith("//"):
            seen_code = True
        i += 1
    return blocks, errors


def find_declarations(source: str) -> List[Tuple[str, str, int]]:
    """(name, kind, 1-based line) for each declaration-shaped line."""
    found = []
    for index, line in enumerate(source.splitlines(), start=1):
        match = _DECL_RE.match(line)
        if match:
            found.append((match.group("name"), match.group("kind"), index))
    return found


def attach_from_source(source: str) -> AttachResult:
    """Attach doc blocks by scanning source text (no AST required)."""
    blocks, errors = scan_doc_blocks(source)
    declarations = find_declarations(source)
    result = AttachResult(errors=list(errors))

    module_blocks = [b for b in blocks if b.kind == "module"]
    if module_blocks:
        # Only a leading module block (before any declaration) is used; the
        # rest were already reported as errors when they followed code.
        first = module_blocks[0]
        result.module_doc = first.text
        for extra in module_blocks[1:]:
            result.orphans.append(extra)

    item_blocks = [b for b in blocks if b.kind == "item"]
    used_decls = set()
    for block in item_blocks:
        # Adjacency rule: the declaration must be the very next line after
        # the doc block. Even a blank line in between breaks attachment.
        target = None
        for name, kind, line_no in declarations:
            if line_no == block.end_line + 1:
                target = (name, kind, line_no)
                break
            if line_no > block.end_line + 1:
                break
        if target is None:
            result.orphans.append(block)
            continue
        name, kind, line_no = target
        if name in used_decls:
            result.orphans.append(block)
            continue
        used_decls.add(name)
        result.attached.append(
            DocAttach(name=name, kind=kind, doc=block.text, decl_line=line_no, doc_start_line=block.start_line)
        )
    return result


def attach_to_declarations(
    source: str,
    declarations: Sequence[Dict],
) -> AttachResult:
    """Attach scanned doc blocks to parser declarations by line position.

    Each declaration is a dict with ``name`` and ``line`` (1-based) keys
    (``kind`` optional, inferred from the name=None default "decl").
    A doc block attaches to a declaration only when the block ends before
    the declaration line and nothing but blank lines separates them - the
    same rule the source scan uses, so both paths agree.
    """
    result = attach_from_source(source)
    if not declarations:
        return result
    blocks, _ = scan_doc_blocks(source)
    attached: List[DocAttach] = []
    orphans: List[DocBlock] = []
    used = set()
    for block in blocks:
        if block.kind != "item":
            continue
        match = None
        for decl in declarations:
            if int(decl.get("line", 0)) == block.end_line + 1:
                match = decl
                break
        if match is None or str(match.get("name")) in used:
            orphans.append(block)
            continue
        used.add(str(match.get("name")))
        attached.append(
            DocAttach(
                name=str(match.get("name")),
                kind=str(match.get("kind", "decl")),
                doc=block.text,
                decl_line=int(match.get("line", 0)),
                doc_start_line=block.start_line,
            )
        )
    result.attached = attached
    result.orphans = [b for b in result.orphans if b.kind == "module"] + orphans
    return result


def render_markdown(result: AttachResult, module_name: str = "module") -> str:
    """Render attached docs as a `whisper doc` markdown page."""
    lines = [f"# `{module_name}`", ""]
    if result.module_doc:
        lines.append(result.module_doc)
        lines.append("")
    for entry in result.attached:
        lines.append(f"## `{entry.name}` ({entry.kind})")
        lines.append("")
        lines.append(entry.doc)
        lines.append("")
    return "\n".join(lines)


_SAMPLE = """//! Greeter module.
//!
//! Says hello politely.

/// Greets one person by name.
///
/// Returns the greeting string.
pub fn greet(name: str) -> str:
    return "hello"

/// Point in 2D space.
struct Point:
    x: int

enum Color:
    Red

/// Orphaned doc with no declaration after it.
"""


def main(argv: Optional[Sequence[str]] = None) -> int:
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    result = attach_from_source(_SAMPLE)
    check("module doc extracted", result.module_doc == "Greeter module.\n\nSays hello politely.")
    check("fn doc attached verbatim",
          result.doc_for("greet") == "Greets one person by name.\n\nReturns the greeting string.")
    check("struct doc attached", result.doc_for("Point") == "Point in 2D space.")
    check("undocumented decl gets nothing (not invented)", result.doc_for("Color") is None)
    check("orphaned trailing doc reported", len(result.orphans) == 1 and "Orphaned" in result.orphans[0].text)
    check("no errors on well-formed sample", result.errors == [])

    late = "fn f() {}\n\n//! too late\n"
    late_result = attach_from_source(late)
    check("late module doc is an error", len(late_result.errors) == 1)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"WHISP233_DOC_FAIL {failed}/{len(checks)}")
        return 1
    print(f"WHISP233_DOC_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
