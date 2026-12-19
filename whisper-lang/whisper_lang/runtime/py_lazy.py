"""WHISP-415: lazy on-demand `pyimport` to keep script startup fast.

``lazy_pyimport("heavy")`` returns a :class:`LazyModule` proxy in
O(1) — no import happens (startup stays in the millisecond budget
regardless of how many modules a script declares). The real module
is imported exactly once, thread-safely, on the first attribute
access (or explicit ``preload()``), and every later access is a plain
delegation. ``repr``/``loaded``/``load_time_ms`` inspecting the proxy
never triggers the import. ``LazyPyImportBridge`` mirrors the v1
``PyImportBridge`` API (``pyimport`` returns a proxy and registers it
under its alias) while ``resolve(name)`` forces any registered proxy.
"""
from __future__ import annotations

import importlib
import sys
import threading
import time


class LazyImportError(ImportError):
    pass


class LazyModule:
    """Module proxy that imports on first real use, exactly once."""

    def __init__(self, module_name: str):
        if not isinstance(module_name, str) or not module_name.strip():
            raise LazyImportError(
                f"module name must be a non-empty string, got {module_name!r}")
        object.__setattr__(self, "_name", module_name)
        object.__setattr__(self, "_module", None)
        object.__setattr__(self, "_lock", threading.Lock())
        object.__setattr__(self, "load_time_ms", None)

    # -- loading -------------------------------------------------------------------
    @property
    def module_name(self) -> str:
        return self._name

    @property
    def loaded(self) -> bool:
        return self._module is not None

    def preload(self):
        """Import now (idempotent) and return the real module."""
        if self._module is None:
            with self._lock:
                if self._module is None:
                    start = time.perf_counter()
                    try:
                        module = importlib.import_module(self._name)
                    except ModuleNotFoundError as exc:
                        from whisper_lang.runtime.py_missing_diag import (
                            MissingPackageError,
                        )
                        raise MissingPackageError(
                            self._name, context="pyimport", exc=exc) from exc
                    object.__setattr__(self, "load_time_ms",
                                       (time.perf_counter() - start) * 1000.0)
                    object.__setattr__(self, "_module", module)
        return self._module

    # -- delegation ------------------------------------------------------------------
    def __getattr__(self, item):
        if item.startswith("_LazyModule__") or item in ("_name", "_module", "_lock"):
            raise AttributeError(item)
        return getattr(self.preload(), item)

    def __setattr__(self, key, value):
        if key.startswith("_") or key in ("load_time_ms",):
            object.__setattr__(self, key, value)
            return
        setattr(self.preload(), key, value)

    def __call__(self, *args, **kwargs):
        module = self.preload()
        if not callable(module):
            raise LazyImportError(f"module {self._name!r} is not callable")
        return module(*args, **kwargs)

    def __dir__(self):
        if self._module is None:
            return []
        return dir(self._module)

    def __repr__(self):
        state = "loaded" if self._module is not None else "not loaded"
        return f"<lazy module {self._name!r} ({state})>"


def lazy_pyimport(module_name: str) -> LazyModule:
    """Create a lazy proxy without importing anything."""
    return LazyModule(module_name)


class LazyPyImportBridge:
    """Drop-in lazy counterpart of the v1 PyImportBridge."""

    def __init__(self):
        self.proxies: dict[str, LazyModule] = {}
        self.modules: dict[str, object] = {}  # alias -> proxy (until resolved)

    def pyimport(self, module_name: str, alias: str | None = None) -> LazyModule:
        proxy = lazy_pyimport(module_name)
        key = alias or module_name.split(".")[-1]
        self.proxies[key] = proxy
        self.modules[key] = proxy
        return proxy

    def is_loaded(self, key: str) -> bool:
        proxy = self.proxies.get(key)
        return bool(proxy and proxy.loaded)

    def resolve(self, key: str):
        """Force-load a registered module and swap in the real one."""
        proxy = self.proxies[key]
        module = proxy.preload()
        self.modules[key] = module
        return module

    def preload_all(self) -> dict:
        return {key: proxy.preload() for key, proxy in self.proxies.items()}

    def stats(self) -> dict:
        return {key: {"loaded": proxy.loaded, "load_time_ms": proxy.load_time_ms}
                for key, proxy in self.proxies.items()}


__all__ = ["LazyImportError", "LazyModule", "lazy_pyimport", "LazyPyImportBridge"]
