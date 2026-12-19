"""C Foreign Function Interface (FFI) via ctypes with explicit unsafe boundaries."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from typing import Any, Dict, Sequence


class UnsafeFFIError(PermissionError):
    """Raised when an FFI call is attempted without an explicit `unsafe=True` boundary."""


_CTYPE_MAP = {
    "i32": ctypes.c_int32,
    "i64": ctypes.c_int64,
    "u32": ctypes.c_uint32,
    "u64": ctypes.c_uint64,
    "f64": ctypes.c_double,
    "cstr": ctypes.c_char_p,
    "void": None,
}


@dataclass(frozen=True)
class CFunctionDecl:
    lib_name: str
    symbol: str
    argtypes: Sequence[str]
    restype: str = "i32"


class CFFIBridge:
    """Declares and invokes external C shared-library functions."""

    def __init__(self) -> None:
        self._libs: Dict[str, ctypes.CDLL] = {}
        self._funcs: Dict[str, Any] = {}

    def _load_lib(self, lib_name: str) -> ctypes.CDLL:
        if lib_name not in self._libs:
            self._libs[lib_name] = ctypes.CDLL(lib_name)
        return self._libs[lib_name]

    def declare(self, decl: CFunctionDecl) -> None:
        lib = self._load_lib(decl.lib_name)
        fn = getattr(lib, decl.symbol)
        fn.argtypes = [_CTYPE_MAP[t] for t in decl.argtypes]
        fn.restype = _CTYPE_MAP[decl.restype]
        self._funcs[decl.symbol] = fn

    def call(self, symbol: str, *args: Any, unsafe: bool = False) -> Any:
        if not unsafe:
            raise UnsafeFFIError(
                f"FFI call to '{symbol}' requires explicit `unsafe=True` boundary"
            )
        if symbol not in self._funcs:
            raise KeyError(f"Undeclared C FFI symbol: {symbol}")
        return self._funcs[symbol](*args)


def default_c_stdlib() -> str:
    """Return the platform C standard library name."""
    return "msvcrt.dll" if sys.platform.startswith("win") else "libc.so.6"
