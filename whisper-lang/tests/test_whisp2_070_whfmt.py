"""Execute the self-hosted formatter's idempotence and comment checks."""
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DELIVERABLE = ROOT / "selfhost" / "whfmt.wh"


def test_whfmt_runtime_checks_layout_comments_and_idempotence():
    result = subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", "run", str(DELIVERABLE)],
        cwd=ROOT.parent, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        check=False, timeout=20,
    )
    assert result.returncode == 0, result.stdout
    assert result.stdout.strip().endswith("WHISP2_070_R2_OK")


def test_whfmt_source_contains_real_line_and_quote_scanning():
    source = DELIVERABLE.read_text(encoding="utf-8")
    for implementation in ("fn split_code_comment", "fn first_word", "fn is_opener",
                            "fn format_source", "while index < len(line)", "stack.pop()"):
        assert implementation in source
