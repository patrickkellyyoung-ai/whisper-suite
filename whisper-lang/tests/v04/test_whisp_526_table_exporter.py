from pathlib import Path


def test_table_exporter_userscript():
    wh_path = Path(__file__).resolve().parent.parent.parent / "examples" / "table_exporter.wh"
    assert wh_path.exists(), f"Missing {wh_path}"
    content = wh_path.read_text(encoding="utf-8")
    assert "==UserScript==" in content
    assert "export_table" in content
    assert "Export CSV" in content
    assert "dom.on_appear" in content


if __name__ == "__main__":
    test_table_exporter_userscript()
    print("WHISP-526_PASS")
