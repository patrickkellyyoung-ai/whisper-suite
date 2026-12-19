"""Acceptance test for WHISP-613: Neovim / Tree-sitter highlight queries for `.wh`."""

from __future__ import annotations

from pathlib import Path


def test_nvim_whisper_syntax_file_is_complete() -> None:
    vim_path = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang\editors\nvim\whisper.vim")
    assert vim_path.is_file(), "whisper.vim missing"
    text = vim_path.read_text(encoding="utf-8")

    for required in (
        'let b:current_syntax = "whisper"',
        "syn keyword whisperKeyword",
        "syn keyword whisperType",
        "syn keyword whisperBoolean",
        "syn match whisperLineComment",
        "syn region whisperString",
        "syn match whisperNumber",
        "syn match whisperDecorator",
        "hi def link whisperKeyword Keyword",
    ):
        assert required in text, f"Missing syntax rule: {required}"


if __name__ == "__main__":
    test_nvim_whisper_syntax_file_is_complete()
    print("WHISP-613 PASS: Neovim whisper.vim syntax rules verified.")