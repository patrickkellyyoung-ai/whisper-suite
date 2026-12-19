import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.money_lib import Err, Ok, add, parse, sub


def test_decimal_strings_do_not_drift():
    total = add(parse("0.10", "USD").value, parse("0.20", "USD").value)
    assert isinstance(total, Ok)
    assert total.value.cents == 30
    assert total.value.format() == "0.30 USD"
    many = parse("0.00", "USD").value
    for _ in range(10):
        many = add(many, parse("0.10", "USD").value).value
    assert many.cents == 100
    assert many.format() == "1.00 USD"


def test_bad_input_is_an_error():
    assert isinstance(parse("1.235", "USD"), Err)
    assert isinstance(parse("abc", "USD"), Err)
    assert parse("1.2", "US").code == "currency"
    mixed = add(parse("1.00", "USD").value, parse("1.00", "EUR").value)
    assert isinstance(mixed, Err) and mixed.code == "currency"


def test_subtraction_can_go_negative():
    owed = sub(parse("1.00", "USD").value, parse("1.25", "USD").value)
    assert isinstance(owed, Ok)
    assert owed.value.format() == "-0.25 USD"
