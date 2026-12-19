"""Run the self-hosted REPL's session and expression acceptance checks."""
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DELIVERABLE = ROOT / "selfhost" / "whrepl.wh"


def test_whrepl_keeps_state_and_recovers_from_invalid_input():
    result = subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", "run", str(DELIVERABLE)],
        cwd=ROOT.parent, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        check=False, timeout=20,
    )
    assert result.returncode == 0, result.stdout
    assert result.stdout.strip().endswith("WHISP2_080_R2_OK")


def test_whrepl_contains_expression_precedence_and_session_commands():
    source = DELIVERABLE.read_text(encoding="utf-8")
    for feature in ("fn tokenize_expression", "fn parse_product", "fn parse_sum",
                    "fn new_session", "fn feed", "fn run_interactive", ":history", ":reset"):
        assert feature in source
