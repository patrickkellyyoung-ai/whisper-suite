import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.py_async_bridge import py_async


async def _async_add(a: int, b: int) -> int:
    await asyncio.sleep(0.001)
    return a + b


def test_py_async_bridge():
    res_sync = asyncio.run(py_async(lambda x: x * 2, 21))
    assert res_sync == 42

    res_coro = asyncio.run(py_async(_async_add, 10, 32))
    assert res_coro == 42


if __name__ == "__main__":
    test_py_async_bridge()
    print("WHISP-398_PASS")
