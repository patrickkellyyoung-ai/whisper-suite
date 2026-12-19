"""WHISP-624: whisper completions for Bash, Zsh, and PowerShell."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.cli.completions import CompletionError, render, suggest


def test_suggest_narrows_subcommands_and_flags():
    assert suggest(["whisper", "b"]) == ["build"]
    assert suggest(["whisper", "build", "--r"]) == ["--release"]
    assert suggest(["whisper", "pkg", "a"]) == ["add"]
    assert suggest(["whisper", "nope", ""]) == []
    assert suggest(["other"]) == []


def test_each_shell_lists_the_same_commands():
    bash = render("bash")
    zsh = render("zsh")
    ps = render("powershell")
    assert "complete -F _whisper_complete whisper" in bash
    assert "build) COMPREPLY=" in bash
    assert "--release --target" in bash
    assert zsh.startswith("#compdef whisper")
    assert "1:command:(build fmt pkg repl run test)" in zsh
    assert "Register-ArgumentCompleter -CommandName whisper" in ps
    assert "'build'" in ps and "'--release'" in ps
    assert "'--check'" in ps


def test_unknown_shell_and_empty_argv_fail():
    try:
        render("cmd")
        raise AssertionError("an unknown shell must fail")
    except CompletionError as exc:
        assert "shell" in str(exc)
    try:
        suggest([])
        raise AssertionError("an empty argv must fail")
    except CompletionError as exc:
        assert "empty" in str(exc)
