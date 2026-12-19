import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.tool_decorator import tool


def test_tool_decorator():
    @tool(description="Add two integers")
    def add(a: int, b: int = 1) -> int:
        return a + b

    meta = add.__whisper_tool__
    assert meta["name"] == "add"
    assert meta["description"] == "Add two integers"
    assert meta["parameters"]["properties"]["a"]["type"] == "integer"
    assert meta["parameters"]["required"] == ["a"]
    assert add(2, 3) == 5


if __name__ == "__main__":
    test_tool_decorator()
    print("WHISP-347_PASS")
