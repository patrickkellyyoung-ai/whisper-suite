"""std.rename: batch regex/template file renamer with dry-run and undo (WHISP-589).

plan(directory, pattern, template) -> list of (src, dst) renames.
apply(plan, journal) renames files and appends a JSON journal for undo.
undo(journal) reverses the most recent journaled batch.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import List, Tuple

Rename = Tuple[str, str]


def plan(directory, pattern: str, template: str, recursive: bool = False) -> List[Rename]:
    """Return renames for files whose name matches ``pattern``.

    ``template`` may use ``\\1``/``{1}``-style groups from the regex (``\\g<name>`` too).
    Raises ValueError if two sources would map to the same destination or the
    destination already exists and is not itself being renamed away.
    """
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(str(root))
    rx = re.compile(pattern)
    candidates = root.rglob("*") if recursive else root.iterdir()
    renames: List[Rename] = []
    for p in sorted(candidates):
        if not p.is_file():
            continue
        m = rx.search(p.name)
        if not m:
            continue
        new_name = m.expand(template)
        if not new_name or "/" in new_name or "\\" in new_name:
            raise ValueError(f"invalid new name {new_name!r} for {p.name!r}")
        renames.append((str(p), str(p.with_name(new_name))))

    dests = [d for _, d in renames]
    if len(set(dests)) != len(dests):
        raise ValueError("two files would be renamed to the same destination")
    sources = {s for s, _ in renames}
    for _, d in renames:
        if os.path.exists(d) and d not in sources:
            raise FileExistsError(f"destination already exists: {d}")
    return renames


def apply(renames: List[Rename], journal) -> int:
    """Perform renames in order, recording each to a JSON journal. Returns count."""
    done: List[Rename] = []
    try:
        for src, dst in renames:
            if os.path.exists(dst):
                raise FileExistsError(f"destination already exists: {dst}")
            os.rename(src, dst)
            done.append((src, dst))
    except Exception:
        for src, dst in reversed(done):
            os.rename(dst, src)
        raise
    Path(journal).write_text(json.dumps({"renames": done}, indent=2), encoding="utf-8")
    return len(done)


def undo(journal) -> int:
    """Reverse a batch written by apply(). Removes the journal afterwards."""
    data = json.loads(Path(journal).read_text(encoding="utf-8"))
    count = 0
    for src, dst in reversed(data["renames"]):
        if os.path.exists(dst) and not os.path.exists(src):
            os.rename(dst, src)
            count += 1
    Path(journal).unlink()
    return count


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="std.rename")
    ap.add_argument("directory")
    ap.add_argument("pattern")
    ap.add_argument("template")
    ap.add_argument("--recursive", action="store_true")
    ap.add_argument("--apply", action="store_true", help="perform renames (default: dry-run)")
    ap.add_argument("--journal", default="rename_journal.json")
    args = ap.parse_args(argv)
    renames = plan(args.directory, args.pattern, args.template, args.recursive)
    for s, d in renames:
        print(f"{s} -> {d}")
    if args.apply:
        print(f"renamed {apply(renames, args.journal)} file(s); journal {args.journal}")
    else:
        print(f"dry-run: {len(renames)} rename(s); pass --apply to execute")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
