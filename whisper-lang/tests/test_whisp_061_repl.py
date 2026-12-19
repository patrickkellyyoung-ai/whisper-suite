"""Tests for WHISP-061 (whisper_lang/vm/repl.py)."""

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.vm.repl import WhisperREPL


def test_repl_multiline_session() -> None:
    repl = WhisperREPL()
    assert repl.eval_line("let x = 10") == "10"
    assert repl.eval_line("x + 5") == "15"
    assert repl.eval_line(":type x") == "i64"
    ast_out = repl.eval_line(":ast x + 5")
    assert "IDENT" in ast_out and "NUMBER" in ast_out
    assert repl.eval_line(":quit") == "bye"
    assert repl.running is False


if __name__ == "__main__":
    test_repl_multiline_session()
    print("WHISP-061 PASS: repl.py multi-line session and :type/:ast/:quit verified")