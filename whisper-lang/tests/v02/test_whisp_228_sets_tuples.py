import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.sets_tuples import WhisperSet, WhisperTuple


def test_sets_and_tuples():
    a = WhisperSet([1, 2, 3])
    b = WhisperSet([3, 4, 5])
    assert a.union(b) == WhisperSet([1, 2, 3, 4, 5])
    assert a.intersection(b) == WhisperSet([3])
    assert a.difference(b) == WhisperSet([1, 2])
    assert a.contains(2)
    assert a.remove(2) and not a.contains(2)

    t = WhisperTuple((10, "ok"), names=("code", "status"))
    assert t[0] == 10
    assert t.get(1) == "ok"
    assert t.code == 10
    assert t.status == "ok"


if __name__ == "__main__":
    test_sets_and_tuples()
    print("WHISP-228_PASS")
