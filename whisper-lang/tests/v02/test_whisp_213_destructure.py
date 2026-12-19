import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.destructure import (
    DestructureError,
    destructure_list,
    destructure_struct,
    destructure_tuple,
)


@dataclass
class Item:
    name: str
    qty: int


def test_destructure_tuple_list_struct():
    t = destructure_tuple(["a", "b"], (10, 20))
    assert t == {"a": 10, "b": 20}

    lst = destructure_list(["head"], "tail", [1, 2, 3, 4])
    assert lst == {"head": 1, "tail": [2, 3, 4]}

    st = destructure_struct(["name", "qty"], Item(name="bolt", qty=5))
    assert st == {"name": "bolt", "qty": 5}

    try:
        destructure_tuple(["a", "b"], (1,))
        assert False, "Expected DestructureError"
    except DestructureError:
        pass


if __name__ == "__main__":
    test_destructure_tuple_list_struct()
    print("WHISP-213_PASS")
