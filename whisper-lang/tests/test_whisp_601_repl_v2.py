"""WHISP-601 acceptance: multi-line repl session with :vars/:type/:load/:reset."""
import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.repl_v2 import ReplQuit, ReplSession, run_repl  # noqa: E402


def test_basic_statements_and_bare_echo():
    s = ReplSession()
    assert s.feed("let x = 41") == []
    assert s.feed("print(x + 1)") == ["42"]
    assert s.feed("x + 1") == ["42"]  # bare expression echoes
    assert s.feed("x") == ["41"]


def test_vars_command_and_type():
    s = ReplSession()
    s.feed('let name = "ada"')
    s.feed("let n = 3")
    s.feed("var flag = true")
    listing = "\n".join(s.feed(":vars"))
    assert "name: Str = 'ada'" in listing
    assert "n: Int = 3" in listing
    assert "flag: Bool = True" in listing
    assert s.feed(":type n") == ["n: Int = 3"]
    assert s.feed(":type n + 1") == ["n + 1: Int = 4"]
    assert s.feed(":type missing_name_xyz") != [""]  # error line, no crash
    assert s.feed(":bogus") and "unknown command" in s.feed(":bogus")[0]


def test_multiline_paren_and_trailing_operator():
    s = ReplSession()
    assert s.feed("let total = (1 +") == []
    assert s.prompt() == ".. "
    assert s.feed("2)") == []
    assert s.feed(":type total") == ["total: Int = 3"]
    assert s.feed("let big = 100 +") == []
    assert s.feed("23") == []
    assert s.feed("big") == ["123"]


def test_multiline_fn_block_then_call():
    s = ReplSession()
    assert s.feed("fn add(a, b):") == []
    assert s.feed("    return a + b") == []
    out = s.feed("")  # blank line closes the block
    assert out == []
    assert s.feed("add(19, 23)") == ["42"]  # fn persists in session env
    listing = "\n".join(s.feed(":vars"))
    assert "add: function" in listing


def test_block_dedent_flushes_and_processes_line():
    s = ReplSession()
    s.feed("fn triple(x):")
    s.feed("    return x * 3")
    out = s.feed("let v = triple(14)")  # dedented line flushes block, then runs
    assert out == []
    assert s.feed("v") == ["42"]


def test_load_and_reset(tmp_path):
    script = tmp_path / "setup.wh"
    script.write_text('let loaded = 7\nprint("setup ran")\n', encoding="utf-8")
    s = ReplSession()
    out = s.feed(f":load {script}")
    assert "setup ran" in out and any("loaded" in line for line in out)
    assert s.feed("loaded") == ["7"]
    assert s.feed(":load /no/such/file.wh")[0].startswith("Error")
    assert s.feed(":reset") == ["environment reset"]
    assert s.feed(":vars") == ["(no variables)"]


def test_errors_are_reported_not_raised():
    s = ReplSession()
    out = s.feed("print(undefined_name_xyz)")
    assert out and out[0].startswith("Error:")
    out2 = s.feed("let broken = (1 +")
    assert out2 == []  # incomplete, waiting
    rest = s.flush()
    assert rest and rest[0].startswith("Error:")


def test_history_and_quit():
    s = ReplSession()
    s.feed("let a = 1")
    s.feed("a + 1")
    hist = s.feed(":history")
    assert len(hist) == 2 and "let a = 1" in hist[0]
    with pytest.raises(ReplQuit):
        s.feed(":quit")
    help_lines = s.feed(":help")
    assert any(":vars" in line for line in help_lines)


def test_run_repl_scripted_session():
    source = io.StringIO("let x = 5\nprint(x * 2)\n:vars\n:quit\n")
    out = io.StringIO()
    assert run_repl(source, out) == 0
    text = out.getvalue()
    assert ">> " in text and "10" in text
    assert "x: Int = 5" in text


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: multi-line buffering, persistent env, :vars/:type/:load/:reset work")
        print("WHISP-601 PASS: multi-line full-language `whisper repl` v2 (`:vars`, `:type`, `:load`, `:reset`)")
    raise SystemExit(rc)
