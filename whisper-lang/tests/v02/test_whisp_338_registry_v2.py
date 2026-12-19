import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.registry_v2 import StdlibRegistryV2


def test_stdlib_registry_v2():
    reg = StdlibRegistryV2()
    mods = reg.list_modules()
    assert len(mods) >= 1
    assert "assert_lib" in mods

    m1 = reg.resolve("assert_lib")
    m2 = reg.resolve("std.assert_lib")
    assert m1 is m2
    assert hasattr(m1, "assert_eq")


if __name__ == "__main__":
    test_stdlib_registry_v2()
    print("WHISP-338_PASS")
