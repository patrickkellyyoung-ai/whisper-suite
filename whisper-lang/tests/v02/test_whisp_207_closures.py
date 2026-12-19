import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.closures import Closure, partial_pipe, pipe


def test_closures_and_pipes():
    factor = 3
    mul = Closure(["x"], lambda env: env["x"] * env["factor"], {"factor": factor})
    add = Closure(["a", "b"], lambda env: env["a"] + env["b"])

    assert mul(4) == 12
    assert add(10, 5) == 15

    res = pipe(4, mul, partial_pipe(lambda x, y: x + y, 8))
    assert res == 20


if __name__ == "__main__":
    test_closures_and_pipes()
    print("WHISP-207_PASS")
