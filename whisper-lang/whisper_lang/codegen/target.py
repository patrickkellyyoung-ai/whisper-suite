"""WHISP-062: backend target abstraction & target triples.

The target-independent codegen contract for Whisper Lang: a parsed
target triple (``arch-vendor-os-abi``), a capability record per
target (pointer width, object format, native/WASM nature, feature
set), and a registry of supported targets with a host detector.
Unsupported triples fail explicitly with the supported list - a
codegen backend must never silently emit Windows objects for a
macOS triple or vice versa.

Supported out of the box: Windows (x86_64/aarch64, MSVC), Linux
(x86_64/aarch64, GNU), macOS (x86_64/aarch64, Darwin), and WASM
(``wasm32-unknown-unknown`` / ``wasm32-wasip1``).
"""
from __future__ import annotations

import platform
import re
from dataclasses import dataclass


class UnsupportedTargetError(ValueError):
    """Raised when a triple has no registered codegen target."""


_ARCH_ALIASES = {
    "amd64": "x86_64", "x64": "x86_64", "arm64": "aarch64",
}
_KNOWN_OSES = {"windows", "linux", "darwin", "macos", "unknown", "wasip1", "wasi", "freebsd", "android", "ios"}


@dataclass(frozen=True)
class TargetTriple:
    """Parsed ``arch-vendor-os[-abi]`` triple (canonical text form)."""

    arch: str
    vendor: str
    os: str
    abi: str = ""

    @classmethod
    def parse(cls, text: str) -> "TargetTriple":
        raw = str(text).strip().lower()
        parts = [p for p in raw.split("-") if p]
        if len(parts) < 2 or len(parts) > 4:
            raise UnsupportedTargetError(
                f"malformed target triple {text!r}: expected arch-vendor-os[-abi]")
        arch = _ARCH_ALIASES.get(parts[0], parts[0])
        if len(parts) == 2:
            vendor, os_name, abi = "unknown", parts[1], ""
        elif len(parts) == 3:
            vendor, os_name, abi = parts[1], parts[2], ""
        else:
            vendor, os_name, abi = parts[1], parts[2], parts[3]
        if os_name == "macos":
            os_name = "darwin"
        if os_name == "wasi":
            os_name = "wasip1"
        return cls(arch=arch, vendor=vendor, os=os_name, abi=abi)

    def __str__(self) -> str:
        text = f"{self.arch}-{self.vendor}-{self.os}"
        return f"{text}-{self.abi}" if self.abi else text

    @property
    def is_windows(self) -> bool:
        return self.os == "windows"

    @property
    def is_linux(self) -> bool:
        return self.os == "linux"

    @property
    def is_macos(self) -> bool:
        return self.os == "darwin"

    @property
    def is_wasm(self) -> bool:
        return self.arch.startswith("wasm") or self.os in ("wasip1",) or self.vendor == "unknown" and self.arch == "wasm32"

    def to_dict(self) -> dict:
        return {"arch": self.arch, "vendor": self.vendor, "os": self.os,
                "abi": self.abi, "triple": str(self)}


@dataclass(frozen=True)
class TargetCapabilities:
    """What a codegen backend may assume about one target."""

    triple: TargetTriple
    pointer_bits: int
    object_format: str  # pe | elf | macho | wasm
    native_executable: bool
    features: frozenset = frozenset()

    @property
    def triple_str(self) -> str:
        return str(self.triple)

    def supports(self, feature: str) -> bool:
        return feature in self.features

    def to_dict(self) -> dict:
        return {"triple": str(self.triple), "pointer_bits": self.pointer_bits,
                "object_format": self.object_format,
                "native_executable": self.native_executable,
                "wasm": self.triple.is_wasm,
                "features": sorted(self.features)}


def _caps(triple_text: str, pointer_bits: int, obj: str, native: bool,
          features: frozenset) -> TargetCapabilities:
    return TargetCapabilities(TargetTriple.parse(triple_text), pointer_bits, obj, native, features)


BUILTIN_TARGETS: tuple[TargetCapabilities, ...] = (
    _caps("x86_64-pc-windows-msvc", 64, "pe", True, frozenset({"native-exec", "threads", "dynamic-link"})),
    _caps("aarch64-pc-windows-msvc", 64, "pe", True, frozenset({"native-exec", "threads", "dynamic-link"})),
    _caps("x86_64-unknown-linux-gnu", 64, "elf", True, frozenset({"native-exec", "threads", "dynamic-link"})),
    _caps("aarch64-unknown-linux-gnu", 64, "elf", True, frozenset({"native-exec", "threads", "dynamic-link"})),
    _caps("x86_64-apple-darwin", 64, "macho", True, frozenset({"native-exec", "threads", "dynamic-link"})),
    _caps("aarch64-apple-darwin", 64, "macho", True, frozenset({"native-exec", "threads", "dynamic-link"})),
    _caps("wasm32-unknown-unknown", 32, "wasm", False, frozenset({"wasm", "no-threads", "portable"})),
    _caps("wasm32-wasip1", 32, "wasm", False, frozenset({"wasm", "wasi", "filesystem"})),
)


def host_triple() -> TargetTriple:
    """Detect the host triple from platform.machine()/system()."""
    machine = (platform.machine() or "").lower()
    arch = _ARCH_ALIASES.get(machine, machine or "x86_64")
    system = platform.system().lower()
    if system == "windows":
        return TargetTriple.parse(f"{arch}-pc-windows-msvc")
    if system == "linux":
        return TargetTriple.parse(f"{arch}-unknown-linux-gnu")
    if system == "darwin":
        return TargetTriple.parse(f"{arch}-apple-darwin")
    return TargetTriple.parse(f"{arch}-unknown-{system or 'unknown'}")


class TargetRegistry:
    """Registry of supported codegen targets keyed by canonical triple."""

    def __init__(self, *, with_builtins: bool = True):
        self._targets: dict[str, TargetCapabilities] = {}
        if with_builtins:
            for caps in BUILTIN_TARGETS:
                self.register(caps)

    def register(self, caps: TargetCapabilities) -> TargetCapabilities:
        key = caps.triple_str
        if key in self._targets:
            raise UnsupportedTargetError(f"target {key!r} already registered")
        self._targets[key] = caps
        return caps

    def get(self, triple: str | TargetTriple) -> TargetCapabilities | None:
        try:
            key = str(TargetTriple.parse(str(triple))) if not isinstance(triple, TargetTriple) else str(triple)
        except UnsupportedTargetError:
            return None
        return self._targets.get(key)

    def require(self, triple: str | TargetTriple) -> TargetCapabilities:
        """Return capabilities or raise listing every supported triple."""
        caps = self.get(triple)
        if caps is None:
            supported = ", ".join(self.supported_triples())
            raise UnsupportedTargetError(
                f"unsupported target {triple!r}; supported targets: {supported}")
        return caps

    def supported_triples(self) -> list[str]:
        return sorted(self._targets)

    def __len__(self) -> int:
        return len(self._targets)

    def __contains__(self, triple: object) -> bool:
        return self.get(triple) is not None  # type: ignore[arg-type]


def default_registry() -> TargetRegistry:
    return TargetRegistry()


def select_backend(triple: str | TargetTriple,
                   registry: TargetRegistry | None = None) -> TargetCapabilities:
    """Resolve the codegen target for a triple (raises when unsupported)."""
    return (registry or default_registry()).require(triple)


__all__ = [
    "BUILTIN_TARGETS",
    "TargetCapabilities",
    "TargetRegistry",
    "TargetTriple",
    "UnsupportedTargetError",
    "default_registry",
    "host_triple",
    "select_backend",
]
