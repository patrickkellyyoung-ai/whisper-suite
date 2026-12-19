"""In-process Python <-> Whisper Lang function bridge."""
from __future__ import annotations

import hashlib
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.full_runtime import run_whisper_program

PASS_TOKEN = "WH_PY_FFI_PASS"
MAX_SOURCE_BYTES = 2 * 1024 * 1024
_RUNTIME_NAMES = {"__name__", "__builtins__", "Ok", "Err", "Some", "WhisperList",
                  "_make_struct_class", "_wh_pyimport", "_wh_import",
                  "_wh_from_import", "py_try", "ask", "json", "json_dumps",
                  "json_loads", "input"}


class FFIError(RuntimeError):
    """Stable bridge error with a machine-readable code."""
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class WhisperModule:
    digest: str
    source_path: Path
    exports: Mapping[str, Any]

    def functions(self) -> tuple[str, ...]:
        return tuple(sorted(name for name, value in self.exports.items()
                            if name not in _RUNTIME_NAMES and not name.startswith("_")
                            and callable(value)))

    def call(self, function: str, *args: Any, **kwargs: Any) -> Any:
        if not isinstance(function, str) or not function:
            raise FFIError("invalid_function", "function name must be non-empty")
        target = self.exports.get(function)
        if target is None or not callable(target):
            raise FFIError("function_not_found", f"Whisper export {function!r} is not callable")
        try:
            return target(*args, **kwargs)
        except Exception as exc:
            raise FFIError("whisper_runtime", f"{function}: {type(exc).__name__}: {exc}") from exc


class WhisperFFI:
    """Thread-safe bounded cache for parsed Whisper modules and Python calls."""
    def __init__(self, max_modules: int = 32):
        if type(max_modules) is not int or max_modules < 1:
            raise ValueError("max_modules must be a positive integer")
        self.max_modules = max_modules
        self._cache: OrderedDict[str, WhisperModule] = OrderedDict()
        self._lock = threading.RLock()

    def load_source(self, source: str, *, source_path: str | Path = "<python-ffi>.wh") -> WhisperModule:
        if not isinstance(source, str):
            raise FFIError("invalid_source", "Whisper source must be text")
        encoded = source.encode("utf-8")
        if not encoded.strip():
            raise FFIError("empty_source", "Whisper source is empty")
        if len(encoded) > MAX_SOURCE_BYTES:
            raise FFIError("source_too_large", f"Whisper source exceeds {MAX_SOURCE_BYTES} bytes")
        path = Path(source_path)
        if str(path) == ".":
            path = Path("<python-ffi>.wh")
        digest = hashlib.sha256(encoded + b"\0" + str(path).encode("utf-8")).hexdigest()
        with self._lock:
            cached = self._cache.get(digest)
            if cached is not None:
                self._cache.move_to_end(digest)
                return cached
        try:
            _, _, exports = run_whisper_program(source, source_path=path, call_main=False)
        except Exception as exc:
            raise FFIError("compile_error", f"{type(exc).__name__}: {exc}") from exc
        module = WhisperModule(digest, path, exports)
        with self._lock:
            self._cache[digest] = module
            self._cache.move_to_end(digest)
            while len(self._cache) > self.max_modules:
                self._cache.popitem(last=False)
        return module

    def load_file(self, path: str | Path) -> WhisperModule:
        file_path = Path(path).resolve()
        try:
            source = file_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise FFIError("source_io", f"cannot read Whisper source {file_path}: {exc}") from exc
        return self.load_source(source, source_path=file_path)

    def call(self, module: WhisperModule, function: str, *args: Any, **kwargs: Any) -> Any:
        if not isinstance(module, WhisperModule):
            raise FFIError("invalid_module", "call requires a WhisperModule from this bridge")
        return module.call(function, *args, **kwargs)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)


def main() -> int:
    import unittest

    class FfiTests(unittest.TestCase):
        def setUp(self):
            self.ffi = WhisperFFI(max_modules=2)
            self.source = "fn add(a, b):\n    return a + b\nfn twice(n):\n    return n * 2\n"

        def test_load_call_and_cache_identity(self):
            module = self.ffi.load_source(self.source)
            self.assertEqual(module.call("add", 7, 9), 16)
            self.assertEqual(self.ffi.call(module, "twice", 11), 22)
            self.assertIs(module, self.ffi.load_source(self.source))
            self.assertEqual(module.functions(), ("add", "twice"))

        def test_missing_exports_compile_errors_and_runtime_errors_are_typed(self):
            module = self.ffi.load_source(self.source)
            with self.assertRaises(FFIError) as missing:
                module.call("absent")
            self.assertEqual(missing.exception.code, "function_not_found")
            with self.assertRaises(FFIError) as compile_error:
                self.ffi.load_source("fn broken(:\n")
            self.assertEqual(compile_error.exception.code, "compile_error")
            bad_runtime = self.ffi.load_source("fn fail():\n    return missing\n")
            with self.assertRaises(FFIError) as runtime_error:
                bad_runtime.call("fail")
            self.assertEqual(runtime_error.exception.code, "whisper_runtime")

        def test_cache_bound_validation_and_clear(self):
            for value in (0, -1, True):
                with self.assertRaises(ValueError):
                    WhisperFFI(value)
            self.ffi.load_source("fn one():\n    return 1\n")
            self.ffi.load_source("fn two():\n    return 2\n")
            self.ffi.load_source("fn three():\n    return 3\n")
            self.assertEqual(len(self.ffi), 2)
            self.ffi.clear()
            self.assertEqual(len(self.ffi), 0)

        def test_invalid_sources(self):
            for source, code in (("", "empty_source"), (None, "invalid_source"),
                                 ("x" * (MAX_SOURCE_BYTES + 1), "source_too_large")):
                with self.assertRaises(FFIError) as error:
                    self.ffi.load_source(source)
                self.assertEqual(error.exception.code, code)

    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(FfiTests))
    if result.wasSuccessful():
        print(PASS_TOKEN)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
