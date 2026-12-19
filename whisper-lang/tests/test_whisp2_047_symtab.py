from pathlib import Path

SYMTAB_PATH = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang\whisper_lang\selfhost\symtab.wh")


def test_symtab_wh_structure_and_functions():
    assert SYMTAB_PATH.exists(), f"Missing {SYMTAB_PATH}"
    src = SYMTAB_PATH.read_text(encoding="utf-8")
    for required_struct in ("struct Symbol", "struct Scope", "struct SymTab"):
        assert required_struct in src, f"Missing {required_struct}"
    for required_fn in ("fn symtab_new", "fn push_scope", "fn pop_scope", "fn define", "fn resolve_local", "fn resolve", "fn main"):
        assert required_fn in src, f"Missing {required_fn}"
    assert "Cannot pop global scope" in src
    assert "Duplicate symbol in current scope" in src
