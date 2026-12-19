import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.extract_list import extract_list


def test_extract_list():
    md = "| name | qty |\n| --- | --- |\n| bolt | 10 |\n| nut | 20 |"
    rows = extract_list(md)
    assert rows == [{"name": "bolt", "qty": "10"}, {"name": "nut", "qty": "20"}]

    csv_txt = "sku,price\nA1,5\nB2,9"
    assert extract_list(csv_txt) == [{"sku": "A1", "price": "5"}, {"sku": "B2", "price": "9"}]

    bullets = "- alpha\n- beta"
    assert extract_list(bullets) == [{"item": "alpha"}, {"item": "beta"}]


if __name__ == "__main__":
    test_extract_list()
    print("WHISP-366_PASS")
