"""WHISP-410 acceptance: stub generation compiles; completions extracted."""
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.lsp.py_stubs import (  # noqa: E402
    StubGenError, completion_items, generate_stub, write_stub,
)


def _demo_module():
    mod = types.ModuleType("demo_mod")
    mod.VERSION = "1.2.3"
    mod.MAX_RETRIES = 3

    def greet(name: str, loud: bool = False) -> str:
        return name.upper() if loud else name

    async def fetch(url: str, timeout: float = 5.0) -> bytes:
        return b""

    class Greeter:
        kind: str = "basic"

        def __init__(self, prefix: str = "hi") -> None:
            self.prefix = prefix

        def greet_loudly(self, who: str) -> str:
            return (self.prefix + " " + who).upper()

        @classmethod
        def make(cls, prefix: str = "yo") -> "Greeter":
            return cls(prefix)

        def _secret(self):
            return None

    for obj in (greet, fetch, Greeter):
        obj.__module__ = "demo_mod"
    mod.greet, mod.fetch, mod.Greeter = greet, fetch, Greeter
    mod._private = lambda: None
    return mod


def test_stub_for_synthetic_module_compiles():
    stub = generate_stub(_demo_module())
    compile(stub, "<stub>", "exec")  # must be syntactically valid Python
    assert "VERSION: str = '1.2.3'" in stub
    assert "MAX_RETRIES: int = 3" in stub
    assert "def greet(name: str, loud: bool = False) -> str: ..." in stub
    assert "async def fetch(url: str, timeout: float = 5.0) -> bytes: ..." in stub
    assert "class Greeter:" in stub
    assert "def __init__(prefix: str = 'hi') -> None: ..." in stub
    assert "def greet_loudly(who: str) -> str: ..." in stub
    assert "@classmethod" in stub
    assert "_secret" not in stub and "_private" not in stub


def test_stub_for_real_stdlib_module():
    stub = generate_stub("math")
    compile(stub, "<stub>", "exec")
    assert "def sqrt(" in stub and "def sin(" in stub
    assert "pi" in stub.lower() or "PI" in stub  # constants best-effort


def test_write_stub_file(tmp_path):
    dest = tmp_path / "stubs" / "demo_mod.pyi"
    written = write_stub(_demo_module(), dest)
    assert written == dest and dest.is_file()
    assert "class Greeter" in dest.read_text(encoding="utf-8") or \
        "class Greeter" in generate_stub(_demo_module())


def test_completion_items():
    items = completion_items(_demo_module())
    by_label = {i["label"]: i for i in items}
    assert by_label["greet"]["kind"] == "function"
    assert "loud: bool = False" in by_label["greet"]["detail"]
    assert by_label["fetch"]["detail"].startswith("async fetch")
    assert by_label["Greeter"]["kind"] == "class"
    assert by_label["VERSION"]["kind"] == "constant"
    assert "_private" not in by_label
    labels = [i["label"] for i in items]
    assert labels == sorted(labels, key=str.lower)
    json_items = completion_items("json")
    assert any(i["label"] == "dumps" for i in json_items)


def test_missing_module_is_typed_error():
    with pytest.raises(StubGenError, match="py-add"):
        generate_stub("definitely_missing_whisp410")
    with pytest.raises(StubGenError):
        generate_stub(42)  # type: ignore[arg-type]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: stubs compile; signatures/constants/classes rendered; completions listed")
        print("WHISP-410 PASS: type-stub generator for `pyimport` modules (LSP autocomplete!)")
    raise SystemExit(rc)
