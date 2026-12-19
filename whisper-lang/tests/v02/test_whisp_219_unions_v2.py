import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.unions_v2 import TypeAliasRegistry, UnionType


def test_aliases_and_union_narrowing():
    reg = TypeAliasRegistry()
    reg.register_alias("UserId", "Int")
    reg.register_alias("IdOrName", UnionType.of("Int", "String"))

    assert reg.resolve("UserId") == "Int"
    assert reg.narrow_in_branch("IdOrName", "String") == "String"

    u = UnionType.of("Int", "String", "Bool")
    rem = u.exclude("Bool")
    assert isinstance(rem, UnionType)
    assert rem.exclude("String") == "Int"


if __name__ == "__main__":
    test_aliases_and_union_narrowing()
    print("WHISP-219_PASS")
