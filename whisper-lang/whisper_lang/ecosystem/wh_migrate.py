"""WHISP2-141-R2: Comprehensive Whisper Lang v1.0 -> v2.0 migration tool (`wh migrate`).

Upgrades Whisper v1.0 projects to v2.0 safely and idempotently:
- Rewrites deprecated `.wh` syntax (`let mut` -> `var`, `fn ...() -> void` -> `fn ...()`,
  `ai.complete(` -> `ask(`, `tensor.zeros(` -> `Tensor::zeros(`, `import std.` -> `use std::`)
- Updates `whisper.toml` (`edition = "1.0"` -> `edition = "2.0"`)
- Supports `--dry-run` unified diff preview, `.bak` backup creation, and JSON audit reports.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Tuple

WH_RULES: List[Tuple[str, re.Pattern[str], str]] = [
    ("let_mut_to_var", re.compile(r"\blet\s+mut\b"), "var"),
    ("void_return_elision", re.compile(r"\)\s*->\s*void\b"), ")"),
    ("ai_complete_to_ask", re.compile(r"\bai\.complete\s*\("), "ask("),
    ("tensor_zeros_v2", re.compile(r"\btensor\.zeros\s*\("), "Tensor::zeros("),
    ("import_std_to_use", re.compile(r"\bimport\s+std\.([A-Za-z0-9_.]+)"), r"use std::\1"),
]

TOML_RULES: List[Tuple[str, re.Pattern[str], str]] = [
    ("edition_1_to_2", re.compile(r'(edition\s*=\s*["\'])1\.[0-9]+(["\'])'), r"\g<1>2.0\2"),
]


@dataclass
class FileMigrationResult:
    path: str
    changed: bool
    rules_applied: List[str] = field(default_factory=list)
    diff: str = ""
    backup_path: str | None = None


@dataclass
class MigrationReport:
    root: str
    dry_run: bool
    files_scanned: int
    files_changed: int
    results: List[FileMigrationResult] = field(default_factory=list)


def migrate_source_text(text: str, is_toml: bool = False) -> Tuple[str, List[str]]:
    """Apply v1.0 -> v2.0 rewrite rules to source text, returning (new_text, applied_rule_names)."""
    rules = TOML_RULES if is_toml else WH_RULES
    out = text
    applied: List[str] = []
    for name, pattern, repl in rules:
        new_out, count = pattern.subn(repl, out)
        if count > 0:
            applied.append(f"{name}({count})")
            out = new_out
    return out, applied


def migrate_project(
    root: str | Path,
    *,
    dry_run: bool = False,
    backup: bool = True,
) -> MigrationReport:
    """Scan and migrate all `.wh` and `whisper.toml` files under ``root``."""
    root_path = Path(root).resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"Migration target does not exist: {root_path}")

    targets: List[Path] = []
    if root_path.is_file():
        targets = [root_path]
    else:
        for p in sorted(root_path.rglob("*")):
            if p.is_file() and (p.suffix == ".wh" or p.name == "whisper.toml"):
                if any(part in {".git", "__pycache__", "node_modules", ".pytest_cache"} for part in p.parts):
                    continue
                targets.append(p)

    results: List[FileMigrationResult] = []
    changed_count = 0

    for fp in targets:
        original = fp.read_text(encoding="utf-8", errors="replace")
        migrated, applied = migrate_source_text(original, is_toml=(fp.name == "whisper.toml"))
        changed = migrated != original
        diff_txt = ""
        bak_path: str | None = None

        if changed:
            changed_count += 1
            diff_txt = "".join(
                difflib.unified_diff(
                    original.splitlines(keepends=True),
                    migrated.splitlines(keepends=True),
                    fromfile=f"a/{fp.name}",
                    tofile=f"b/{fp.name}",
                )
            )
            if not dry_run:
                if backup:
                    bak = fp.with_suffix(fp.suffix + ".v1.bak")
                    shutil.copy2(fp, bak)
                    bak_path = str(bak)
                fp.write_text(migrated, encoding="utf-8")

        results.append(
            FileMigrationResult(
                path=str(fp),
                changed=changed,
                rules_applied=applied,
                diff=diff_txt,
                backup_path=bak_path,
            )
        )

    return MigrationReport(
        root=str(root_path),
        dry_run=dry_run,
        files_scanned=len(targets),
        files_changed=changed_count,
        results=results,
    )


def _self_test() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "whisper.toml").write_text('[package]\nname = "demo"\nedition = "1.0"\n', encoding="utf-8")
        (p / "app.wh").write_text(
            "import std.io\nfn main() -> void {\n  let mut x = tensor.zeros(4)\n  let y = ai.complete(\"hi\")\n}\n",
            encoding="utf-8",
        )

        # Dry run must not mutate files
        dry = migrate_project(p, dry_run=True)
        assert dry.files_scanned == 2 and dry.files_changed == 2
        assert 'edition = "1.0"' in (p / "whisper.toml").read_text(encoding="utf-8")

        # Real run must migrate + create backups
        live = migrate_project(p, dry_run=False, backup=True)
        assert live.files_changed == 2
        assert 'edition = "2.0"' in (p / "whisper.toml").read_text(encoding="utf-8")
        migrated_wh = (p / "app.wh").read_text(encoding="utf-8")
        assert "use std::io" in migrated_wh
        assert "fn main() {" in migrated_wh
        assert "var x = Tensor::zeros(4)" in migrated_wh
        assert 'ask("hi")' in migrated_wh
        assert (p / "app.wh.v1.bak").exists()

        # Idempotency: second run makes zero changes
        again = migrate_project(p, dry_run=False, backup=False)
        assert again.files_changed == 0


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="wh migrate", description="Migrate Whisper Lang v1.0 projects to v2.0")
    ap.add_argument("path", nargs="?", default=None, help="Project directory or file to migrate")
    ap.add_argument("--dry-run", action="store_true", help="Preview diffs without writing changes")
    ap.add_argument("--no-backup", action="store_true", help="Skip creating .v1.bak backups")
    ap.add_argument("--json", action="store_true", help="Output report as JSON")
    ap.add_argument("--self-test", action="store_true", help="Run built-in migration self-test")
    args = ap.parse_args(argv)

    if args.self_test or args.path is None:
        _self_test()
        print("WHISP2-141-R2_OK: wh migrate v1.0->v2.0 self-test passed")
        return 0

    rep = migrate_project(args.path, dry_run=args.dry_run, backup=not args.no_backup)
    if args.json:
        print(json.dumps(asdict(rep), indent=2))
    else:
        print(f"wh migrate: scanned={rep.files_scanned} changed={rep.files_changed} dry_run={rep.dry_run}")
        for r in rep.results:
            if r.changed:
                print(f"  * {r.path}: {', '.join(r.rules_applied)}")
                if args.dry_run and r.diff:
                    print(r.diff)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
