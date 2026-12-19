from pathlib import Path


def test_json_inventory_example():
    wh_path = Path(__file__).resolve().parent.parent / "examples" / "json_inventory.wh"
    assert wh_path.exists(), f"Missing {wh_path}"
    content = wh_path.read_text(encoding="utf-8")
    assert "struct Item" in content
    assert "Result<Item, str>" in content
    assert "fn main()" in content


if __name__ == "__main__":
    test_json_inventory_example()
    print("WHISP-167_PASS")
