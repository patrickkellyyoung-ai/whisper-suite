"""WHISP-141: load several .wh files and check the frontend agrees across them."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.lexer import tokenize  # noqa: E402
from whisper_lang.frontend.parser import ImportStmt, parse_program  # noqa: E402
from whisper_lang.frontend.source_mgr import SourceError, SourceManager  # noqa: E402

TOKEN = "WHISP_141_OK"

FILES = {
    "math.wh": "fn add(a, b) -> int:\n    return a\n",
    "greet.wh": "fn hello(name) -> string:\n    return name\n",
    "main.wh": "from math import add\nfrom greet import hello\nfn main():\n    let n = add\n    return n\n",
}


def _write_tree(directory: Path) -> list[Path]:
    paths = []
    for name, text in FILES.items():
        path = directory / name
        path.write_text(text, encoding="utf-8")
        paths.append(path)
    return paths


def test_three_files_parse_and_imports_resolve(tmp_path: Path) -> None:
    paths = _write_tree(tmp_path)
    manager = SourceManager()
    modules = {}
    for path in paths:
        loaded = manager.load(path)
        text = loaded.text
        assert loaded.locate(0).line == 1
        assert loaded.locate(0).col == 1
        lexemes = [tok.lexeme for tok in tokenize(text)]
        assert "fn" in lexemes
        modules[path.stem] = parse_program(text)
    assert len(manager) == 3
    assert {fn.name for fn in modules["math"].functions} == {"add"}
    assert {fn.name for fn in modules["greet"].functions} == {"hello"}
    imports = [stmt for stmt in modules["main"].statements if isinstance(stmt, ImportStmt)]
    assert [(item.module, item.names) for item in imports] == [("math", ("add",)), ("greet", ("hello",))]
    defined = {name: {fn.name for fn in mod.functions} for name, mod in modules.items()}
    for item in imports:
        assert item.module in defined
        assert set(item.names) <= defined[item.module]
    main_fn = modules["main"].functions[0]
    assert main_fn.name == "main"
    assert any(getattr(stmt, "name", None) == "n" for stmt in main_fn.body)


def test_bad_utf8_is_rejected_without_replacing(tmp_path: Path) -> None:
    path = tmp_path / "bad.wh"
    path.write_bytes(b"fn x():\n    \xff\n")
    try:
        SourceManager().load(path)
    except SourceError as exc:
        assert exc.code == "SOURCE_INVALID_UTF8"
        return
    raise AssertionError("invalid UTF-8 was accepted")


def main() -> int:
    import pytest
    rc = pytest.main([__file__, "-q"])
    if rc != 0:
        print("FAIL frontend")
        return int(rc) or 1
    print("PASS files=3")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
