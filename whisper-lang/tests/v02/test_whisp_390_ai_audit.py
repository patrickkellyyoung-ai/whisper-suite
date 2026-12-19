"""WHISP-390 acceptance: whisper audit security scanner for .wh scripts.

Run: python tests/v02/test_whisp_390_ai_audit.py
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.ai_audit import (  # noqa: E402
    main as audit_main, scan_directory, scan_file, scan_source,
)

DIRTY = """pyimport "os"
fn main() -> int:
    let password = "hunter2secret"
    let h = hashlib.md5(data)
    return eval(user_input)
"""


def rules(findings):
    return [(f.rule, f.line) for f in findings]


def test_dirty_wh_file_all_rules():
    findings = scan_source(DIRTY, filename="main.wh")
    got = rules(findings)
    assert ("powerful-pyimport", 1) in got, got
    assert ("hardcoded-secret", 3) in got, got
    assert ("weak-crypto", 4) in got, got
    assert ("eval-exec", 5) in got, got
    secret = [f for f in findings if f.rule == "hardcoded-secret"][0]
    assert secret.severity == "high" and secret.col > 1
    assert secret.snippet.startswith("let password")
    assert all(f.filename == "main.wh" for f in findings)


def test_more_rules():
    src = (
        "pyimport subprocess\n"
        "let a = os.system(cmd)\n"
        "let b = subprocess.run(x, shell=True)\n"
        "let c = pickle.loads(blob)\n"
        "let url = \"http://example.com\"\n"
        "shutil.rmtree(path)\n"
        "let d = yaml.load(text)\n"
    )
    got = {f.rule for f in scan_source(src, filename="x.wh")}
    assert {"shell-exec", "unsafe-deserialize", "plain-http",
            "dangerous-fs", "powerful-pyimport"} <= got, got


def test_clean_file_no_findings():
    clean = (
        "fn add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "fn main() -> int:\n"
        "    let total = add(20, 22)\n"
        "    return total\n"
    )
    findings = scan_source(clean, filename="clean.wh")
    assert findings == [], findings


def test_parse_error_finding():
    bad = "fn broken(:\n    return 1\n"
    findings = scan_source(bad, filename="broken.wh")
    perr = [f for f in findings if f.rule == "parse-error"]
    assert len(perr) == 1 and perr[0].severity == "high" and perr[0].line >= 1
    # same text as .py source: no parser pass, no parse-error rule
    assert not [f for f in scan_source(bad, filename="broken.py")
                if f.rule == "parse-error"]


def test_suppression_comments():
    src = (
        "let password = \"hunter2secret\"  # audit-ignore hardcoded-secret\n"
        "let api_key = \"abcdef123456\"  # audit-ignore\n"
        "let x = eval(src)  # audit-ignore-next-line\n"
        "let y = eval(src)\n"
        "# audit-ignore-next-line eval-exec\n"
        "let z = eval(src)\n"
        "let secret = \"zzz999999\"\n"
    )
    findings = scan_source(src, filename="s.wh")
    got = rules(findings)
    assert ("hardcoded-secret", 1) not in got  # suppressed same-line specific
    assert ("hardcoded-secret", 2) not in got  # suppressed same-line bare
    assert ("eval-exec", 3) in got             # next-line marker on SAME line doesn't suppress itself
    assert ("eval-exec", 4) not in got         # ...but suppresses the following line (bare = all rules)
    assert ("eval-exec", 6) not in got         # suppressed by previous line
    assert ("hardcoded-secret", 7) in got      # unsuppressed still caught


def test_scan_file_and_directory():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "a.wh").write_text(DIRTY, encoding="utf-8")
        (root / "b.wh").write_text("fn f() -> int:\n    return 1\n", encoding="utf-8")
        sub = root / "sub"
        sub.mkdir()
        (sub / "c.py").write_text("x = eval(y)\n", encoding="utf-8")
        (sub / "note.txt").write_text("eval( ignored extension\n", encoding="utf-8")
        report = scan_directory(root)
        assert report.files_scanned == 3, report.files_scanned
        assert any(f.filename.endswith("a.wh") for f in report.findings)
        assert any(f.filename.endswith("c.py") for f in report.findings)
        assert not any("note.txt" in f.filename for f in report.findings)
        counts = report.counts()
        assert counts["high"] >= 3 and counts["medium"] >= 1
        assert not report.ok
        single = scan_file(root / "b.wh")
        assert single.ok and single.files_scanned == 1


def test_cli_exit_codes_and_json():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        dirty = root / "dirty.wh"
        dirty.write_text(DIRTY, encoding="utf-8")
        clean = root / "clean.wh"
        clean.write_text("fn f() -> int:\n    return 1\n", encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert audit_main([str(clean)]) == 0
            assert audit_main([str(dirty)]) == 1           # high findings
            assert audit_main([str(dirty), "--fail-on", "never"]) == 0
            assert audit_main([str(dirty), "--fail-on=low"]) == 1
        assert "[HIGH]" in out.getvalue() or "hardcoded-secret" in out.getvalue()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert audit_main([str(dirty), "--json"]) == 1
        payload = json.loads(out.getvalue())
        assert payload["files_scanned"] == 1 and payload["counts"]["high"] >= 2
        assert payload["findings"][0]["rule"]
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            assert audit_main([]) == 2
            assert audit_main([str(root / "missing.wh")]) == 2
            assert audit_main([str(clean), "--bogus"]) == 2
            assert audit_main([str(clean), "--fail-on", "fatal"]) == 2


def test_cli_medium_only_file_fail_on():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "m.wh"
        p.write_text('let u = "http://example.com"\nfn f() -> int:\n    return 1\n',
                     encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert audit_main([str(p)]) == 0                # default fail-on high
            assert audit_main([str(p), "--fail-on", "medium"]) == 1


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-390 PASS: whisper audit ({len(tests)} tests) - rules, suppression, CLI exit codes")
    print("WHISP390_AI_AUDIT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
