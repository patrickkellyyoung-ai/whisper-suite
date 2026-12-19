"""WHISP-235: Core language v0.2 conformance suite (60 positive/negative cases)."""
from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.diagnostics.pretty import Diagnostic, format_diagnostic, suggest_identifier
from whisper_lang.sema.mutability_v2 import assert_mutable_safe, check_mutability
from whisper_lang.vm.async_v2 import TaskGroup, gather, run_async, with_timeout
from whisper_lang.vm.call_args import bind_call_args, parse_param_list
from whisper_lang.vm.null_safety import eval_optional_chain, null_coalesce, safe_getattr, safe_index
from whisper_lang.vm.numbers_v2 import parse_number, safe_div, safe_floordiv
from whisper_lang.vm.op_overload import TraitRegistry


@dataclass
class _Vec:
    x: int
    y: int


def run_60_conformance_cases() -> int:
    passed = 0

    # 1-10: Mutability (5 positive, 5 negative)
    for src in [
        "var a = 1\na = 2\n",
        "var b = 0\nb += 3\n",
        "var c = 10\nc -= 4\n",
        "let d = 5\nlet e = d == 5\n",
        "fn f(x):\n    var y = x\n    y += 1\n",
    ]:
        assert check_mutability(src) == []
        assert_mutable_safe(src)
        passed += 1

    for src in [
        "let a = 1\na = 2\n",
        "let b = 0\nb += 1\n",
        "let c = 5\nc -= 2\n",
        "let d = 3\nd *= 2\n",
        "fn f(p):\n    p = 9\n",
    ]:
        assert len(check_mutability(src)) == 1
        passed += 1

    # 11-20: Call args (6 positive, 4 negative)
    p1 = parse_param_list("a, b=2, *rest")
    assert bind_call_args(p1, [1]) == {"a": 1, "b": 2, "rest": ()}; passed += 1
    assert bind_call_args(p1, [1, 3]) == {"a": 1, "b": 3, "rest": ()}; passed += 1
    assert bind_call_args(p1, [1, 3, 4, 5]) == {"a": 1, "b": 3, "rest": (4, 5)}; passed += 1
    assert bind_call_args(p1, [], {"a": 7}) == {"a": 7, "b": 2, "rest": ()}; passed += 1
    p2 = parse_param_list("x, y=10")
    assert bind_call_args(p2, [5]) == {"x": 5, "y": 10}; passed += 1
    assert bind_call_args(p2, [], {"x": 1, "y": 2}) == {"x": 1, "y": 2}; passed += 1

    for call in [
        lambda: bind_call_args(p2, []),
        lambda: bind_call_args(p2, [1, 2, 3]),
        lambda: bind_call_args(p2, [1], {"x": 2}),
        lambda: bind_call_args(p2, [1], {"unknown": 2}),
    ]:
        try:
            call()
            raise AssertionError("expected TypeError")
        except TypeError:
            passed += 1

    # 21-30: Operator overloading (8 positive, 2 negative)
    reg = TraitRegistry()
    reg.register(_Vec, "Add", {"add": lambda a, b: _Vec(a.x + b.x, a.y + b.y)})
    reg.register(_Vec, "Sub", {"sub": lambda a, b: _Vec(a.x - b.x, a.y - b.y)})
    reg.register(_Vec, "Eq", {"eq": lambda a, b: a.x == b.x and a.y == b.y})
    reg.register(_Vec, "Display", {"fmt": lambda a: f"Vec({a.x},{a.y})"})
    v1, v2 = _Vec(3, 4), _Vec(1, 2)
    assert reg.eq(reg.add(v1, v2), _Vec(4, 6)); passed += 1
    assert reg.eq(reg.sub(v1, v2), _Vec(2, 2)); passed += 1
    assert reg.display(v1) == "Vec(3,4)"; passed += 1
    assert reg.has_trait(v1, "Add") is True; passed += 1
    assert reg.has_trait(v1, "Sub") is True; passed += 1
    assert reg.has_trait(v1, "Eq") is True; passed += 1
    assert reg.has_trait(v1, "Display") is True; passed += 1
    assert reg.add(10, 20) == 30; passed += 1
    assert reg.eq(v1, v2) is False; passed += 1
    try:
        reg.register(_Vec, "Bogus", {})
        raise AssertionError("expected ValueError")
    except ValueError:
        passed += 1

    # 31-40: Null safety (10 cases)
    obj = SimpleNamespace(a=SimpleNamespace(b=[10, 20]))
    assert eval_optional_chain(obj, [("attr", "a"), ("attr", "b"), ("index", 1)], 0) == 20; passed += 1
    assert eval_optional_chain(obj, [("attr", "a"), ("attr", "b"), ("index", 9)], -1) == -1; passed += 1
    assert eval_optional_chain(None, [("attr", "a")], "fb") == "fb"; passed += 1
    assert safe_getattr(None, "x") is None; passed += 1
    assert safe_getattr({"k": 5}, "k") == 5; passed += 1
    assert safe_index([1, 2], 5) is None; passed += 1
    assert safe_index(None, 0) is None; passed += 1
    assert null_coalesce(0, 99) == 0; passed += 1
    assert null_coalesce("", "fb") == ""; passed += 1
    assert null_coalesce(None, "fb") == "fb"; passed += 1

    # 41-46: Diagnostics (6 cases)
    assert suggest_identifier("prnt", ["print", "len"]) == "print"; passed += 1
    assert suggest_identifier("xyzzy", ["print", "len"]) is None; passed += 1
    d = Diagnostic("W001", "bad", 1, 5, 3, "fix it")
    txt = format_diagnostic("let foo = 1", d, "t.wh")
    assert "error[W001]: bad" in txt; passed += 1
    assert "--> t.wh:1:5" in txt; passed += 1
    assert "^^^" in txt; passed += 1
    assert "help: fix it" in txt; passed += 1

    # 47-50: Async v2 (4 cases)
    async def _a(x: int) -> int:
        await asyncio.sleep(0.005)
        return x + 1

    async def _grp() -> list[int]:
        async with TaskGroup() as tg:
            t1 = tg.spawn(_a(1))
            t2 = tg.spawn(_a(2))
        return await gather(t1, t2)

    assert run_async(_grp) == [2, 3]; passed += 1
    assert run_async(lambda: with_timeout(_a(10), 1.0)) == 11; passed += 1

    async def _slow() -> None:
        await asyncio.sleep(2.0)

    async def _to() -> bool:
        try:
            await with_timeout(_slow(), 0.01)
            return False
        except asyncio.TimeoutError:
            return True

    assert run_async(_to) is True; passed += 1
    assert run_async(lambda: gather(_a(4), _a(5))) == [5, 6]; passed += 1

    # 51-60: Numbers v2 (10 cases)
    assert parse_number("1_000_000") == 1000000; passed += 1
    assert parse_number("0xFF") == 255; passed += 1
    assert parse_number("0b1010") == 10; passed += 1
    assert parse_number("0o77") == 63; passed += 1
    assert parse_number("1.5_0") == 1.5; passed += 1
    assert parse_number("0.1d") + parse_number("0.2d") == Decimal("0.3"); passed += 1
    assert safe_div(9, 3) == 3.0; passed += 1
    assert safe_div(9, 0, default=0) == 0; passed += 1
    assert safe_floordiv(9, 2) == 4; passed += 1
    assert safe_floordiv(9, 0, default=-1) == -1; passed += 1

    assert passed == 60, f"expected 60 cases, got {passed}"
    return passed


def main() -> int:
    count = run_60_conformance_cases()
    print(f"WHISP-235 PASS: {count}/60 core language v0.2 conformance cases passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
