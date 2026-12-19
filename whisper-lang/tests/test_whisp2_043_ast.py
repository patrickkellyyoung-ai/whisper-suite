"""Execute the self-hosted typed AST arena and check its public surface."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DELIVERABLE = ROOT / "selfhost" / "ast.wh"
TOKEN = "WHISP2_043_R2_OK"


def test_ast_arena_program_runs_generation_traversal_and_stale_handle_assertions():
    result = subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", "run", str(DELIVERABLE)],
        cwd=ROOT.parent, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, check=False, timeout=20,
    )
    assert result.returncode == 0, result.stdout
    assert result.stdout.strip().endswith(TOKEN)


def test_ast_module_exposes_typed_nodes_spans_arena_and_cycle_safe_walk():
    source = DELIVERABLE.read_text(encoding="utf-8")
    for feature in ("fn make_span", "fn make_arena", "fn allocate", "fn literal",
                    "fn name", "fn binary", "fn let_node", "fn block", "fn function",
                    "fn get_node", "fn walk", "fn reset_arena", "fn arena_stats",
                    "stale AST handle generation", "handle belongs to another arena"):
        assert feature in source


def test_ast_whisper_source_passes_project_checker():
    result = subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", "check", str(DELIVERABLE)],
        cwd=ROOT.parent, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, check=False, timeout=20,
    )
    assert result.returncode == 0, result.stdout


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider", "-p", "no:tmpdir"])
    if result == 0:
        print("WHISP2_043_R2_TESTS_OK")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
