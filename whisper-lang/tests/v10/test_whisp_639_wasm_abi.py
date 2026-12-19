"""WHISP-639 acceptance: WASM memory & string passing ABI.

Run: python tests/v10/test_whisp_639_wasm_abi.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.wasm_abi import (  # noqa: E402
    PAGE_SIZE, AbiError, LinearMemory, MemoryTrap, WasmModule,
)


def test_linear_memory_read_write_and_grow():
    mem = LinearMemory(initial_pages=1, max_pages=4)
    assert mem.size == PAGE_SIZE and mem.pages == 1
    mem.write(100, b"hello")
    assert mem.read(100, 5) == b"hello"
    mem.write_u32(8, 0xDEADBEEF)
    assert mem.read_u32(8) == 0xDEADBEEF
    mem.write_u64(16, 0x1122334455667788)
    assert mem.read_u64(16) == 0x1122334455667788
    assert mem.grow(2) == 1 and mem.pages == 3
    assert mem.read(100, 5) == b"hello"  # contents survive growth


def test_out_of_bounds_traps():
    mem = LinearMemory()
    for fn in (
        lambda: mem.read(-1, 1),
        lambda: mem.read(PAGE_SIZE, 1),
        lambda: mem.read(PAGE_SIZE - 2, 4),
        lambda: mem.write(PAGE_SIZE - 1, b"ab"),
        lambda: mem.read_u32(PAGE_SIZE - 2),
    ):
        try:
            fn()
        except MemoryTrap:
            pass
        else:
            raise AssertionError("expected MemoryTrap")
    # growth cap is an AbiError, not a trap
    small = LinearMemory(initial_pages=1, max_pages=1)
    try:
        small.grow(1)
    except AbiError:
        pass
    else:
        raise AssertionError("expected AbiError beyond page cap")


def test_alloc_alignment_and_distinct_live():
    m = WasmModule()
    ptrs = [m.alloc(n) for n in (1, 3, 8, 9, 100)]
    assert all(p % 8 == 0 for p in ptrs), ptrs
    assert len(set(ptrs)) == len(ptrs)
    # live ranges never overlap
    spans = sorted((p, p + n) for p, n in zip(ptrs, (1, 3, 8, 9, 100)))
    for (a0, a1), (b0, _) in zip(spans, spans[1:]):
        assert a1 <= b0, spans
    assert m.allocator.live_allocations() == 5


def test_dealloc_reuse_and_double_free():
    m = WasmModule()
    p = m.alloc(32)
    m.dealloc(p, 32)
    p2 = m.alloc(32)
    assert p2 == p, "freed block should be reused"
    m.dealloc(p2, 32)
    for fn in (
        lambda: m.dealloc(p2, 32),          # double free
        lambda: m.dealloc(123456, 8),       # wild pointer
    ):
        try:
            fn()
        except AbiError:
            pass
        else:
            raise AssertionError("expected AbiError on bad dealloc")
    q = m.alloc(16)
    try:
        m.dealloc(q, 8)                     # size mismatch
    except AbiError:
        pass
    else:
        raise AssertionError("expected AbiError on size mismatch")
    assert m.allocator.is_live(q)


def test_string_roundtrip_unicode():
    m = WasmModule()
    for s in ("", "hello", "héllo→世界", "x" * 5000):
        ptr, length = m.write_string(s)
        assert length == len(s.encode("utf-8"))
        assert m.read_string(ptr, length) == s
        m.free_string(ptr, length)
    assert m.allocator.live_allocations() == 0


def test_cstring_roundtrip_and_bounds():
    m = WasmModule()
    ptr = m.write_cstring("null-terminated")
    assert m.memory.read(ptr, 15) == b"null-terminated"
    assert m.read_cstring(ptr) == "null-terminated"
    # unterminated string at the very end of memory runs into the trap
    end = m.memory.size - 3
    m.memory.write(end, b"abc")  # no NUL before the bound
    try:
        m.read_cstring(end)
    except MemoryTrap:
        pass
    else:
        raise AssertionError("expected MemoryTrap scanning unterminated C string")


def test_invalid_utf8_rejected():
    m = WasmModule()
    ptr, length = m.write_bytes(b"\xff\xfe invalid")
    try:
        m.read_string(ptr, length)
    except AbiError:
        pass
    else:
        raise AssertionError("expected AbiError on invalid UTF-8")


def test_bytes_roundtrip_and_stats():
    m = WasmModule()
    data = bytes(range(256)) * 4
    ptr, length = m.write_bytes(data)
    assert m.read_bytes(ptr, length) == data
    st = m.stats()
    assert st["live_allocations"] == 1 and st["live_bytes"] == len(data)
    assert st["pages"] >= 1 and st["memory_bytes"] == st["pages"] * PAGE_SIZE
    m.dealloc(ptr, length)
    assert m.stats()["live_allocations"] == 0


def test_exports_and_call_dispatch():
    m = WasmModule()
    ex = m.exports()
    assert {"memory", "alloc", "dealloc", "write_string", "read_string"} <= set(ex)
    assert ex["memory"][1] is m.memory
    ptr = m.call_export("alloc", 24)
    assert isinstance(ptr, int) and ptr % 8 == 0
    m.call_export("dealloc", ptr, 24)
    for fn in (
        lambda: m.call_export("nope", 1),
        lambda: m.call_export("alloc", -1),
        lambda: m.call_export("alloc", "big"),
        lambda: m.call_export("alloc", 2**31),
        lambda: m.call_export("alloc", True),
    ):
        try:
            fn()
        except AbiError:
            pass
        else:
            raise AssertionError("expected AbiError from call_export validation")


def test_out_of_memory_at_cap():
    m = WasmModule(initial_pages=1, max_pages=1)
    ok = m.alloc(PAGE_SIZE - 16)
    assert ok == 0
    try:
        m.alloc(1024)  # bump would exceed the single page and growth is capped... 
    except AbiError:
        pass
    else:
        # allocator may split/reuse only live space; a fresh bump beyond
        # the page must fail one way or another (trap or AbiError)
        raise AssertionError("expected allocation failure at memory cap")


def test_growth_on_demand_within_cap():
    m = WasmModule(initial_pages=1, max_pages=4)
    big = b"y" * (PAGE_SIZE * 2)
    ptr, length = m.write_bytes(big)
    assert m.read_bytes(ptr, length) == big
    assert m.stats()["pages"] == 2  # exactly grown to fit 2 pages of payload


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-639 PASS: wasm ABI ({len(tests)} tests) - memory/alloc/string passing")
    print("WHISP639_WASM_ABI_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
