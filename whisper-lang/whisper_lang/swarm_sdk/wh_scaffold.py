"""One-command ``.wh`` project scaffolder for swarm tickets (WHISP2-088).

Whisper Lang v2.0 Pillar 3: ``wh new --ticket <ID>`` creates a ready-to-run
project directory for an Agora ticket:

    <dir>/
      whisper.toml               package manifest (name, version, ticket, token)
      README.md                  ticket goal, file map, run/verify commands
      ticket.json                machine-readable ticket metadata + file digests
      src/main.wh                runnable starter program (prints the token)
      tests/test_<slug>.wh       runnable native .wh test (asserts + token)

The generated ``.wh`` files execute on the Whisper VM and pass the native
Agora adapter (``agora_wh_runner.run_wh_test``): the pass token is derived from
the ticket id (``WHISP2-088-R2`` -> ``WHISP2_088_R2_OK``) and declared in a
``# token:`` comment. Existing non-empty directories are never overwritten
unless ``--force`` is passed; invalid ticket ids / traversal names are
rejected before any file is written.

CLI:
    python wh_scaffold.py WHISP2-088-R2 [--dir DIR] [--name NAME]
                           [--force] [--json] [--dry-run]
    python wh_scaffold.py --ticket WHISP2-088-R2 ...
    python wh_scaffold.py                 # no args: run bundled tests

Exit codes: 0 created, 1 scaffold/validation error, 2 usage error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

PASS_TOKEN = "WHISP2_088_OK"

_TICKET_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*-\d+(?:-R\d+)?$")
_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")


class ScaffoldError(ValueError):
    """Raised for invalid tickets, names, or unsafe target directories."""


def normalize_ticket(ticket: str) -> str:
    """Validate and upper-case a ticket id (e.g. whisp2-088-r2 -> WHISP2-088-R2)."""
    if not isinstance(ticket, str):
        raise ScaffoldError("ticket id must be a string")
    t = ticket.strip().upper()
    if not _TICKET_RE.match(t):
        raise ScaffoldError(
            f"invalid ticket id {ticket!r}; expected e.g. WHISP2-088-R2 or REALM-033")
    return t


def pass_token(ticket: str) -> str:
    """Deterministic pass token for a ticket: WHISP2-088-R2 -> WHISP2_088_R2_OK."""
    t = normalize_ticket(ticket)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", t).strip("_").upper()
    return slug + "_OK"


def slugify_ticket(ticket: str) -> str:
    """Directory/file slug: WHISP2-088-R2 -> whisp2_088_r2."""
    t = normalize_ticket(ticket)
    return re.sub(r"[^A-Za-z0-9]+", "_", t).strip("_").lower()


def project_name(ticket: str, name: Optional[str] = None) -> str:
    if name is None:
        return slugify_ticket(ticket)
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ScaffoldError(
            f"invalid project name {name!r}; use letters, digits, '_' or '-'")
    return name


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_files(ticket: str, name: Optional[str] = None) -> dict[str, str]:
    """Return the scaffold's relative-path -> text file map."""
    t = normalize_ticket(ticket)
    proj = project_name(t, name)
    tok = pass_token(t)
    slug = slugify_ticket(t)
    test_rel = f"tests/test_{slug}.wh"

    whisper_toml = (
        "[package]\n"
        f'name = "{proj}"\n'
        'version = "0.1.0"\n'
        'edition = "2.0"\n'
        f'ticket = "{t}"\n'
        f'pass_token = "{tok}"\n'
        "\n"
        "[test]\n"
        f'entry = "{test_rel}"\n'
        "\n"
        "[swarm]\n"
        'runner = "agora_wh_runner"\n'
        'mode = "wh-native"\n'
    )

    main_wh = (
        f"# {t} scaffolded by `wh new --ticket {t}`\n"
        f"# token: {tok}\n"
        "\n"
        "fn add(a: Int, b: Int) -> Int:\n"
        "    return a + b\n"
        "\n"
        "fn main():\n"
        "    let result = add(2, 3)\n"
        "    assert(result == 5)\n"
        f'    print("{tok}")\n'
        "    return true\n"
    )

    test_wh = (
        f"# native .wh test for {t} (scaffolded by wh new)\n"
        f"# token: {tok}\n"
        "\n"
        "fn add(a: Int, b: Int) -> Int:\n"
        "    return a + b\n"
        "\n"
        "fn main():\n"
        "    assert(add(2, 3) == 5)\n"
        "    assert(add(-1, 1) == 0)\n"
        f'    print("{tok}")\n'
        "    return true\n"
    )

    readme = (
        f"# {t}\n"
        "\n"
        f"Project `{proj}` scaffolded by `wh new --ticket {t}`.\n"
        "\n"
        "## Files\n"
        "\n"
        "- `whisper.toml` — manifest (name, ticket, pass token, test entry)\n"
        "- `src/main.wh` — runnable starter program\n"
        f"- `{test_rel}` — runnable native `.wh` test\n"
        "- `ticket.json` — machine-readable ticket metadata and file digests\n"
        "\n"
        "## Run and verify\n"
        "\n"
        "```\n"
        f"python whisper_lang/swarm_sdk/agora_wh_runner.py {test_rel}\n"
        "```\n"
        "\n"
        f"Expected pass token: `{tok}`\n"
    )

    ticket_meta = {
        "ticket": t,
        "name": proj,
        "slug": slug,
        "pass_token": tok,
        "entry": test_rel,
        "files": {
            "whisper.toml": _sha256(whisper_toml),
            "src/main.wh": _sha256(main_wh),
            test_rel: _sha256(test_wh),
            "README.md": _sha256(readme),
        },
    }
    ticket_json = json.dumps(ticket_meta, indent=2) + "\n"

    return {
        "whisper.toml": whisper_toml,
        "README.md": readme,
        "src/main.wh": main_wh,
        test_rel: test_wh,
        "ticket.json": ticket_json,
    }


@dataclass
class ScaffoldResult:
    ticket: str
    token: str
    root: str
    project_dir: str
    files: list[dict[str, Any]]
    dry_run: bool = False

    @property
    def file_paths(self) -> list[str]:
        return [f["path"] for f in self.files]

    def as_dict(self) -> dict[str, Any]:
        return {
            "ticket": self.ticket,
            "token": self.token,
            "root": self.root,
            "project_dir": self.project_dir,
            "dry_run": self.dry_run,
            "files": self.files,
        }


def scaffold_project(root: str | Path, ticket: str, *, name: Optional[str] = None,
                     force: bool = False, dry_run: bool = False) -> ScaffoldResult:
    """Create the ticket's `.wh` project under ``root``."""
    t = normalize_ticket(ticket)
    proj = project_name(t, name)
    files = build_files(t, name)

    root_path = Path(root)
    if root_path.exists() and not root_path.is_dir():
        raise ScaffoldError(f"root is not a directory: {root_path}")
    project_dir = (root_path / proj).resolve()
    # Defense in depth: the resolved project dir must stay directly under root.
    if project_dir.parent != root_path.resolve():
        raise ScaffoldError("project directory escapes the target root")

    if not dry_run:
        if project_dir.exists():
            if not project_dir.is_dir():
                raise ScaffoldError(f"target exists and is not a directory: {project_dir}")
            existing = list(project_dir.iterdir())
            if existing and not force:
                raise ScaffoldError(
                    f"target directory is not empty: {project_dir} (use --force to overwrite)")
        root_path.mkdir(parents=True, exist_ok=True)
        project_dir.mkdir(exist_ok=True)
        for rel, content in files.items():
            dest = project_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8", newline="\n")

    entries: list[dict[str, Any]] = []
    for rel, content in files.items():
        dest = project_dir / rel
        entries.append({
            "path": str(dest),
            "relative": rel,
            "sha256": _sha256(content),
            "bytes": len(content.encode("utf-8")),
        })
    return ScaffoldResult(
        ticket=t,
        token=pass_token(t),
        root=str(root_path.resolve()),
        project_dir=str(project_dir),
        files=entries,
        dry_run=dry_run,
    )


# ---- CLI ---------------------------------------------------------------------

def _run_self_tests() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[2] / "tests"
    suite = unittest.defaultTestLoader.discover(
        str(tests), pattern="test_whisp2_088_wh_scaffold.py")
    if suite.countTestCases() == 0:
        print("no wh scaffold tests discovered", file=sys.stderr)
        return 1
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    print(PASS_TOKEN + ": wh new swarm ticket scaffolder verified")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        return _run_self_tests()
    parser = argparse.ArgumentParser(
        prog="wh new",
        description="Scaffold a Whisper Lang v2.0 project for a swarm ticket")
    parser.add_argument("ticket", nargs="?", help="ticket id, e.g. WHISP2-088-R2")
    parser.add_argument("--ticket", dest="ticket_opt", default=None,
                        help="ticket id (alternative to positional)")
    parser.add_argument("--dir", default=".", help="parent directory for the project")
    parser.add_argument("--name", default=None, help="override project directory name")
    parser.add_argument("--force", action="store_true",
                        help="overwrite generated files in a non-empty target dir")
    parser.add_argument("--json", action="store_true", help="emit JSON result")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate and show files without writing")
    args = parser.parse_args(args_list)
    ticket = args.ticket_opt or args.ticket
    if not ticket:
        print("error: a ticket id is required (positional or --ticket)", file=sys.stderr)
        return 2
    try:
        res = scaffold_project(args.dir, ticket, name=args.name,
                               force=args.force, dry_run=args.dry_run)
    except ScaffoldError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(res.as_dict(), indent=2))
    else:
        action = "would create" if res.dry_run else "created"
        print(f"{action} {res.ticket} project at {res.project_dir} "
              f"(pass token {res.token})")
        for entry in res.files:
            print(f"  {entry['relative']}  {entry['bytes']} bytes  sha256={entry['sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
