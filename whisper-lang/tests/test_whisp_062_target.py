# WHISP-062: backend target abstraction tests.
#
# Acceptance: reports target capabilities and rejects unsupported
# targets. Covers triple parsing/canonicalization, the builtin
# registry (Windows/Linux/macOS/WASM), host detection consistency,
# duplicate registration, and explicit unsupported-target errors.
#
# Run: python tests/test_whisp_062_target.py
from __future__ import annotations

import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.target import (  # noqa: E402
    BUILTIN_TARGETS,
    TargetCapabilities,
    TargetRegistry,
    TargetTriple,
    UnsupportedTargetError,
    default_registry,
    host_triple,
    select_backend,
)


def test_triple_parsing_and_canonicalization():
    t = TargetTriple.parse("x86_64-pc-windows-msvc")
    assert (t.arch, t.vendor, t.os, t.abi) == ("x86_64", "pc", "windows", "msvc")
    assert str(t) == "x86_64-pc-windows-msvc"
    assert t.is_windows and not t.is_linux and not t.is_macos and not t.is_wasm

    assert TargetTriple.parse("AMD64-pc-windows-msvc").arch == "x86_64"
    assert TargetTriple.parse("arm64-apple-darwin").arch == "aarch64"
    assert TargetTriple.parse("aarch64-apple-macos").os == "darwin"
    assert TargetTriple.parse("wasm32-wasip1").os == "wasip1"
    assert TargetTriple.parse("wasm32-wasip1").is_wasm
    assert TargetTriple.parse("aarch64-apple-darwin").is_macos
    assert TargetTriple.parse("x86_64-unknown-linux-gnu").is_linux
    # Two-part shorthand: arch-os.
    two = TargetTriple.parse("x86_64-linux")
    assert (two.vendor, two.os, two.abi) == ("unknown", "linux", "")
    assert str(two) == "x86_64-unknown-linux"

    for bad in ("", "justone", "a-b-c-d-e"):
        try:
            TargetTriple.parse(bad)
        except UnsupportedTargetError:
            pass
        else:
            raise AssertionError(f"malformed triple accepted: {bad!r}")


def test_builtin_registry_capabilities():
    registry = default_registry()
    assert len(registry) == len(BUILTIN_TARGETS) == 8
    expectations = {
        "x86_64-pc-windows-msvc": (64, "pe", True),
        "aarch64-pc-windows-msvc": (64, "pe", True),
        "x86_64-unknown-linux-gnu": (64, "elf", True),
        "aarch64-unknown-linux-gnu": (64, "elf", True),
        "x86_64-apple-darwin": (64, "macho", True),
        "aarch64-apple-darwin": (64, "macho", True),
        "wasm32-unknown-unknown": (32, "wasm", False),
        "wasm32-wasip1": (32, "wasm", False),
    }
    for triple, (bits, fmt, native) in expectations.items():
        caps = registry.require(triple)
        assert caps.pointer_bits == bits, triple
        assert caps.object_format == fmt, triple
        assert caps.native_executable is native, triple
        assert caps.triple_str == str(TargetTriple.parse(triple))  # canonical form
        assert caps.to_dict()["triple"] == caps.triple_str
    wasm = registry.require("wasm32-unknown-unknown")
    assert wasm.supports("wasm") and not wasm.supports("threads")
    win = registry.require("x86_64-pc-windows-msvc")
    assert win.supports("native-exec") and win.supports("dynamic-link")


def test_unsupported_targets_rejected_with_supported_list():
    registry = default_registry()
    for bad in ("riscv64-unknown-freebsd", "x86_64-pc-solaris", "sparc-sun-solaris"):
        try:
            registry.require(bad)
        except UnsupportedTargetError as exc:
            message = str(exc)
            assert "x86_64-pc-windows-msvc" in message and "wasm32-unknown-unknown" in message
        else:
            raise AssertionError(f"unsupported target accepted: {bad}")
    assert registry.get("riscv64-unknown-freebsd") is None
    assert "x86_64-pc-windows-msvc" in registry
    assert "nope" not in registry


def test_registry_extension_and_duplicates():
    registry = TargetRegistry(with_builtins=False)
    caps = TargetCapabilities(TargetTriple.parse("riscv64gc-unknown-linux-gnu"),
                              64, "elf", True, frozenset({"native-exec"}))
    registry.register(caps)
    assert registry.require("riscv64gc-unknown-linux-gnu").object_format == "elf"
    try:
        registry.register(caps)
    except UnsupportedTargetError as exc:
        assert "already registered" in str(exc)
    else:
        raise AssertionError("duplicate target registration accepted")


def test_host_triple_and_select_backend():
    host = host_triple()
    system = platform.system().lower()
    if system == "windows":
        assert host.is_windows and host.abi == "msvc"
    elif system == "darwin":
        assert host.is_macos
    elif system == "linux":
        assert host.is_linux
    # The detected host must be a supported builtin on this machine.
    caps = select_backend(host)
    assert caps.triple_str == str(host)
    assert caps.native_executable is True
    print(f"  host triple: {host} -> capabilities {caps.to_dict()}")


def test_select_backend_unknown_raises():
    try:
        select_backend("mips64-unknown-linux-gnuabi64")
    except UnsupportedTargetError as exc:
        assert "unsupported target" in str(exc)
    else:
        raise AssertionError("unknown backend target selected")


test_triple_parsing_and_canonicalization()
test_builtin_registry_capabilities()
test_unsupported_targets_rejected_with_supported_list()
test_registry_extension_and_duplicates()
test_host_triple_and_select_backend()
test_select_backend_unknown_raises()

print("WHISP-062 PASS: target triples parsed/canonicalized; capabilities per builtin; unsupported targets rejected by name")
print("WHISP062_TARGET_OK")
