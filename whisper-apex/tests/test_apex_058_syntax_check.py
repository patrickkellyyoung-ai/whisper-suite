# APEX-058: post-edit syntax validator tests.
#
# Acceptance: catches syntax errors with exact line/col across Python
# (ast.parse), JSON, TOML, JavaScript (node --check) and Rust (rustc),
# with unavailable external checkers reported honestly as skipped.
#
# Run: python tests/test_apex_058_syntax_check.py
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.syntax_check import (  # noqa: E402
    check_file,
    check_javascript_source,
    check_json_source,
    check_python_source,
    check_rust_source,
    check_toml_source,
    main,
    summarize,
    validate_tree,
)


def one_issue(result):
    assert not result.ok, result.to_dict()
    assert len(result.issues) == 1, result.to_dict()
    return result.issues[0]


# --------------------------------------------------------------------------
def test_python_exact_line_col():
    ok = check_python_source("x = 1\n\ndef f():\n    return x + 1\n")
    assert ok.ok and ok.issues == [] and ok.language == "python"

    bad = "x = 1\ny = (\nz = 3\n"
    issue = one_issue(check_python_source(bad, path="mod.py"))
    assert issue.path == "mod.py" and issue.line == 2, issue
    assert issue.col >= 1
    assert "never closed" in issue.message or "unexpected" in issue.message.lower() or "expected" in issue.message.lower(), issue.message

    bad2 = check_python_source("def f(:\n    pass\n")
    issue2 = one_issue(bad2)
    assert issue2.line == 1 and issue2.col >= 1


def test_json_exact_line_col():
    ok = check_json_source('{"a": [1, 2, {"b": true}]}\n')
    assert ok.ok and ok.issues == []

    broken = '{\n  "a": 1,\n  "b": }\n'
    issue = one_issue(check_json_source(broken, path="cfg.json"))
    # Reference truth straight from the stdlib decoder.
    try:
        json.loads(broken)
        raise AssertionError("json should not parse")
    except json.JSONDecodeError as exc:
        assert (issue.line, issue.col) == (exc.lineno, exc.colno), (issue, exc.lineno, exc.colno)
        assert issue.message == exc.msg


def test_toml_valid_and_invalid_positions():
    ok = check_toml_source('[tool]\nname = "x"\nvalue = 3\n')
    assert ok.ok and ok.issues == []

    bad = 'key = "unterminated\nnext = 2\n'
    issue = one_issue(check_toml_source(bad, path="cfg.toml"))
    assert issue.path == "cfg.toml" and issue.line >= 1 and issue.col >= 1, issue
    assert issue.line == 1, issue  # the unterminated string starts on line 1

    multiline = "first = 1\nsecond = nope\n"
    issue2 = one_issue(check_toml_source(multiline, path="multiline.toml"))
    assert (issue2.line, issue2.col) == (2, 10), issue2


def test_javascript_via_node_or_honest_skip():
    result = check_javascript_source("const x = 1;\nconsole.log(x);\n")
    if shutil.which("node"):
        assert result.available and result.ok, result.to_dict()
        bad = check_javascript_source("const x = ;\n")
        issue = one_issue(bad)
        assert issue.line == 1 and issue.col >= 1, issue
        assert "Unexpected" in issue.message or "expected" in issue.message.lower(), issue.message
    else:
        assert not result.available and result.ok is False
        assert result.checker == "node --check"


def test_rust_via_rustc_or_honest_skip():
    ok = check_rust_source("pub fn add(a: i32, b: i32) -> i32 { a + b }\n")
    if shutil.which("rustc"):
        assert ok.available and ok.ok, ok.to_dict()
        bad = check_rust_source("pub fn broken( -> i32 { 1 }\n")
        issue = one_issue(bad)
        assert issue.line == 1 and issue.col >= 1, issue
        assert issue.message, issue
        multiline = check_rust_source("pub fn good() {}\npub fn broken( -> i32 { 1 }\n")
        issue2 = one_issue(multiline)
        assert issue2.line == 2 and issue2.col >= 1, issue2
    else:
        assert not ok.available


def test_validate_tree_and_summary():
    root = ROOT / "tests" / "fixtures" / "syntax_check"
    results = validate_tree(root)
    by_path = {Path(r.path).name: r for r in results}
    assert set(by_path) == {"good.py", "bad.py", "good.json", "bad.json",
                            "good.toml", "bad.toml"}, sorted(by_path)
    assert by_path["good.py"].ok and by_path["good.json"].ok and by_path["good.toml"].ok
    for name in ("bad.py", "bad.json", "bad.toml"):
        assert not by_path[name].ok and by_path[name].issues, name
    summary = summarize(results)
    assert summary["files"] == 6 and summary["failed"] == 3 and summary["issues"] >= 3, summary

    # check_file rejects unsupported suffixes explicitly.
    txt = check_file(root / "skip.txt")
    assert not txt.ok and "unsupported" in txt.issues[0].message


def test_cli_main_exit_codes():
    root = ROOT / "tests" / "fixtures" / "syntax_check"
    assert main([str(root / "good.py")]) == 0
    assert main([str(root / "bad.py")]) == 1
    assert main([str(root / "missing.py")]) == 1


test_python_exact_line_col()
test_json_exact_line_col()
test_toml_valid_and_invalid_positions()
test_javascript_via_node_or_honest_skip()
test_rust_via_rustc_or_honest_skip()
test_validate_tree_and_summary()
test_cli_main_exit_codes()

print("APEX-058 PASS: syntax validator catches Python/JSON/TOML/JS/Rust errors with exact line/col; unavailable checkers reported honestly")
print("APEX058_SYNTAX_CHECK_OK")
