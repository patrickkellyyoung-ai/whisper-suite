"""Pillar 3 integration smoke: scaffold -> build -> test -> mint for `.wh` (WHISP2-115).

Pipeline, each step gated on the one before it:

  1. scaffold  create the ticket's `.wh` project with wh_scaffold
  2. build     re-read every generated file and check its sha256 against the scaffold record
  3. test      run every tests/*.wh through agora_wh_runner (native Whisper VM)
  4. mint      only if all tests pass, write a receipt payload in the runner smoke schema

    python pillar3_smoke.py [TICKET] [--dir DIR]     default ticket WHISP2-115-R2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import agora_wh_runner as R  # noqa: E402
import wh_scaffold as W  # noqa: E402

DEFAULT_TICKET = "WHISP2-115-R2"
SMOKE_TOKEN = "PILLAR3_SMOKE_OK"


class SmokeError(RuntimeError):
    pass


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_build(scaffold: W.ScaffoldResult) -> list[str]:
    """Return the relative paths whose on-disk bytes do not match the scaffold record."""
    mismatches = []
    for entry in scaffold.files:
        p = Path(entry["path"])
        if not p.is_file() or _sha_file(p) != entry["sha256"]:
            mismatches.append(entry["relative"])
    return mismatches


def run_smoke(parent: str | Path, ticket: str = DEFAULT_TICKET, *,
              mint_path: Optional[str | Path] = None) -> dict[str, Any]:
    """Run the full pipeline. Returns a report dict; raises SmokeError on a failed step."""
    steps: list[dict[str, Any]] = []

    # 1. scaffold
    scaffold = W.scaffold_project(parent, ticket)
    steps.append({"step": "scaffold", "ok": True, "project_dir": scaffold.project_dir,
                  "files": len(scaffold.files)})

    # 2. build: every recorded file must exist on disk with the recorded sha256
    mismatches = verify_build(scaffold)
    steps.append({"step": "build", "ok": not mismatches, "mismatched": mismatches})
    if mismatches:
        raise SmokeError(f"build step: generated files do not match scaffold record: {mismatches}")

    # 3. test: run every tests/*.wh natively
    test_files = sorted(str(p) for p in Path(scaffold.project_dir, "tests").glob("*.wh"))
    if not test_files:
        raise SmokeError("test step: project has no tests/*.wh")
    suite = R.run_wh_suite(test_files, token=scaffold.token)
    steps.append({"step": "test", "ok": suite["passed"], "total": suite["total"],
                  "passed_count": suite["passed_count"], "failed_count": suite["failed_count"]})
    if not suite["passed"]:
        raise SmokeError(f"test step: {suite['failed_count']} of {suite['total']} tests failed")

    # 4. mint: receipt payload in the runner smoke schema, one result per test file
    report: dict[str, Any] = {
        "ticket": scaffold.ticket,
        "token": scaffold.token,
        "project_dir": scaffold.project_dir,
        "steps": steps,
        "suite_run_id": suite["suite_run_id"],
        "results": suite["results"],
        "passed": True,
    }
    if mint_path is not None:
        out = Path(mint_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["mint_path"] = str(out)
    steps.append({"step": "mint", "ok": True, "mint_path": report.get("mint_path")})
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ticket", nargs="?", default=DEFAULT_TICKET)
    ap.add_argument("--dir", default=None, help="parent directory (default: a fresh temp dir)")
    args = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    parent = args.dir or tempfile.mkdtemp(prefix="pillar3_smoke_")
    try:
        report = run_smoke(parent, args.ticket, mint_path=Path(parent) / "mint.json")
    except (SmokeError, W.ScaffoldError, R.WhRunnerError) as exc:
        print(f"PILLAR3_SMOKE_FAIL: {exc}")
        return 1
    for step in report["steps"]:
        print(f"step {step['step']}: {'ok' if step['ok'] else 'FAIL'}")
    print(f"{SMOKE_TOKEN}: {report['ticket']} scaffold/build/test/mint complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
