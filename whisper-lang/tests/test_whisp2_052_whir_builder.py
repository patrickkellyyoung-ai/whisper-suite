from pathlib import Path


def main():
    wh_path = Path(__file__).resolve().parents[1] / "whisper_lang" / "selfhost" / "whir_builder.wh"
    src = wh_path.read_text(encoding="utf-8")

    required_symbols = [
        "struct WhirInst",
        "struct WhirBlock",
        "struct WhirBuilder",
        "fn new_whir_builder",
        "fn fresh_ssa",
        "fn new_block",
        "fn set_insert_point",
        "fn emit_const",
        "fn emit_binop",
        "fn emit_call",
        "fn emit_branch",
        "fn emit_ret",
        "fn whir_dump",
    ]
    for sym in required_symbols:
        assert sym in src, f"Missing symbol: {sym}"

    assert src.count("{") == src.count("}"), "Unbalanced braces in whir_builder.wh"
    assert len(src.splitlines()) >= 60

    print("WHISP2-052-R2_OK")


if __name__ == "__main__":
    main()
