"""Execute the self-hosted .wh linter's rule checks (WHISP2-071-R2).

Runs selfhost/whlint.wh through the Whisper CLI. Its own main() asserts exact
findings for: clean code (none), unused let (line-numbered), stub bodies (pass
and raise NotImplementedError), names used only inside strings or comments
(still unused), underscore names (exempt), a variable read by a nested function
(not unused), and trivial asserts.
"""
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DELIVERABLE = ROOT / "whisper_lang" / "selfhost" / "whlint.wh"


def test_whlint_runtime_checks_all_rules():
    result = subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", "run", str(DELIVERABLE)],
        cwd=ROOT.parent, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        check=False, timeout=60,
    )
    assert result.returncode == 0, result.stdout
    assert result.stdout.strip().endswith("WHISP2_071_R2_OK")


def test_whlint_source_defines_each_rule():
    source = DELIVERABLE.read_text(encoding="utf-8")
    for implementation in ("fn lint_source", "fn enclosing_fn", "fn region_end",
                            "fn blank_strings", "fn identifiers", "fn int_text",
                            "unused-variable", "stub-function", "trivial-assert"):
        assert implementation in source


if __name__ == "__main__":
    test_whlint_runtime_checks_all_rules()
    test_whlint_source_defines_each_rule()
    print("WHISP2-071-R2 PASS")
