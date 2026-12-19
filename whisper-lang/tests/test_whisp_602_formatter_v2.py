"""WHISP-602 acceptance: comment-preserving idempotent fmt (indent + brace)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.cli.main import main as cli_main  # noqa: E402
from whisper_lang.tools.formatter_v2 import (  # noqa: E402
    FormatError, format_file, format_source, is_formatted, split_code_comment,
)

MESSY = """# header comment
fn main():
        let x = 1   # inline note
        if x > 0:
                print("a#b: not a comment")   # trailing
        elif x == 0:
                print("zero")
        else:
                print("neg")


print("done")
"""

EXPECTED_INDENT = """# header comment
fn main():
    let x = 1  # inline note
    if x > 0:
        print("a#b: not a comment")  # trailing
    elif x == 0:
        print("zero")
    else:
        print("neg")

print("done")
"""

EXPECTED_BRACE = """# header comment
fn main() {
    let x = 1  # inline note
    if x > 0 {
        print("a#b: not a comment")  # trailing
    } elif x == 0 {
        print("zero")
    } else {
        print("neg")

    }
}
print("done")
"""


def test_indent_style_exact_and_idempotent():
    out = format_source(MESSY)
    assert out == EXPECTED_INDENT
    assert format_source(out) == out  # idempotent
    assert is_formatted(out) is True
    assert is_formatted(MESSY) is False


def test_brace_style_conversion_and_idempotent():
    out = format_source(MESSY, style="brace")
    assert out == EXPECTED_BRACE
    assert format_source(out, style="brace") == out  # brace input is stable


def test_comments_preserved_verbatim():
    src = "# top\nlet a = 1 # one\n# standalone\nlet b = 2#tight\n"
    out = format_source(src)
    assert "# top" in out and "# one" in out and "# standalone" in out
    assert "let b = 2  #tight" in out
    assert format_source(out) == out


def test_strings_do_not_trigger_comment_or_opener():
    code, comment = split_code_comment('let s = "a#b" # real')
    assert code.strip() == 'let s = "a#b"' and comment == "# real"
    src = 'let s = "ends with colon:"\nprint(s)\n'
    out = format_source(src)
    assert out == src  # no phantom block opened by the colon in the string


def test_tabs_and_blank_runs_normalised():
    src = "let a = 1\n\n\n\n\tlet b = 2   \n"
    out = format_source(src)
    assert out == "let a = 1\n\nlet b = 2\n"
    assert format_source(out) == out


def test_validation():
    with pytest.raises(FormatError):
        format_source("let x = 1\n", style="tabs")
    with pytest.raises(FormatError):
        format_source("let x = 1\n", indent_size=0)
    with pytest.raises(FormatError):
        format_source(42)  # type: ignore[arg-type]


def test_format_file_and_check(tmp_path):
    target = tmp_path / "app.wh"
    target.write_text(MESSY, encoding="utf-8")
    assert format_file(target, check=True) is False
    assert format_file(target) is True
    assert target.read_text(encoding="utf-8") == EXPECTED_INDENT
    assert format_file(target, check=True) is True
    with pytest.raises(FormatError):
        format_file(tmp_path / "missing.wh")


def test_cli_fmt_styles(tmp_path, capsys):
    target = tmp_path / "app.wh"
    target.write_text(MESSY, encoding="utf-8")
    assert cli_main(["fmt", str(target), "--check"]) == 1
    assert cli_main(["fmt", str(target)]) == 0
    assert target.read_text(encoding="utf-8") == EXPECTED_INDENT
    assert cli_main(["fmt", str(target), "--check"]) == 0
    assert cli_main(["fmt", str(target), "--style", "brace"]) == 0
    assert target.read_text(encoding="utf-8") == EXPECTED_BRACE
    assert cli_main(["fmt", str(target), "--style", "brace", "--check"]) == 0
    capsys.readouterr()


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: comments preserved, indent+brace layouts exact and idempotent, CLI wired")
        print("WHISP-602 PASS: comment-preserving idempotent `whisper fmt` v2 (indent + brace)")
    raise SystemExit(rc)
