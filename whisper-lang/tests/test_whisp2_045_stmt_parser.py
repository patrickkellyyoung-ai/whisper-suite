"""Execute the delivered self-host parser through the project's Whisper runtime."""
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DELIVERABLE = ROOT / "selfhost" / "stmt_parser.wh"


def test_selfhost_parser_parses_struct_enum_function_and_nested_statements():
    result = subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", "run", str(DELIVERABLE)],
        cwd=ROOT.parent, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        check=False, timeout=20,
    )
    assert result.returncode == 0, result.stdout
    assert result.stdout.strip().endswith("WHISP2_045_R2_OK")


def test_deliverable_exposes_complete_top_level_parse_dispatch():
    source = DELIVERABLE.read_text(encoding="utf-8")
    for production in ("fn parse_struct", "fn parse_enum", "fn parse_function",
                       "fn parse_statement", "fn parse_program"):
        assert production in source
