import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.decorators import cache, deprecated, retry, timeit


def test_builtin_decorators():
    calls = {"count": 0}

    @cache
    def fib(n: int) -> int:
        calls["count"] += 1
        if n <= 1:
            return n
        return fib(n - 1) + fib(n - 2)

    assert fib(10) == 55
    assert calls["count"] == 11

    attempts = {"n": 0}

    @retry(max_attempts=3)
    def flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("transient")
        return "ok"

    assert flaky() == "ok"
    assert attempts["n"] == 3

    @timeit
    def work() -> int:
        return sum(range(100))

    assert work() == 4950
    assert work.last_elapsed_s >= 0.0

    @deprecated("use new_fn")
    def old_fn() -> int:
        return 7

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert old_fn() == 7
        assert len(caught) == 1
        assert issubclass(caught[0].category, DeprecationWarning)


if __name__ == "__main__":
    test_builtin_decorators()
    print("WHISP-216_PASS")
