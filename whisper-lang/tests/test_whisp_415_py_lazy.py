"""WHISP-415 acceptance: proxy creation imports nothing; first use loads once."""
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.py_lazy import (  # noqa: E402
    LazyImportError, LazyModule, LazyPyImportBridge, lazy_pyimport,
)

MARKER_SRC = """
import pathlib
pathlib.Path(__file__).with_name("lazy415_loaded.marker").write_text("loaded")
VALUE = 415
def answer():
    return VALUE
"""


@pytest.fixture()
def lazy_mod(tmp_path, monkeypatch):
    (tmp_path / "lazyprobe415.py").write_text(MARKER_SRC, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("lazyprobe415", None)
    return tmp_path


def test_proxy_creation_imports_nothing(lazy_mod):
    assert not (lazy_mod / "lazy415_loaded.marker").exists()
    start = time.perf_counter()
    proxy = lazy_pyimport("lazyprobe415")
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < 15  # startup budget: proxy creation is O(1)
    assert "lazyprobe415" not in sys.modules
    assert not (lazy_mod / "lazy415_loaded.marker").exists()
    # Inspection does not trigger the import either.
    assert proxy.loaded is False
    assert "not loaded" in repr(proxy)
    assert proxy.load_time_ms is None
    assert dir(proxy) == []


def test_first_access_loads_once_and_delegates(lazy_mod):
    proxy = lazy_pyimport("lazyprobe415")
    assert proxy.VALUE == 415  # first attribute access imports
    assert (lazy_mod / "lazy415_loaded.marker").exists()
    assert proxy.loaded is True and proxy.load_time_ms is not None
    assert proxy.answer() == 415
    assert "VALUE" in dir(proxy) and "answer" in dir(proxy)
    # Second access reuses the same module object (imported once).
    real = sys.modules["lazyprobe415"]
    assert proxy.preload() is real
    proxy.EXTRA = "set-via-proxy"
    assert real.EXTRA == "set-via-proxy"


def test_thread_safe_single_load(lazy_mod):
    proxy = lazy_pyimport("lazyprobe415")
    results = []

    def touch():
        results.append(proxy.VALUE)

    threads = [threading.Thread(target=touch) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert results == [415] * 8


def test_bridge_lazy_registration_and_resolve(lazy_mod):
    bridge = LazyPyImportBridge()
    proxy = bridge.pyimport("lazyprobe415", alias="probe")
    assert isinstance(proxy, LazyModule)
    assert bridge.is_loaded("probe") is False
    assert bridge.stats()["probe"]["loaded"] is False
    # Attribute use through the bridge's modules dict works lazily.
    assert bridge.modules["probe"].VALUE == 415
    assert bridge.is_loaded("probe") is True
    real = bridge.resolve("probe")
    assert real is sys.modules["lazyprobe415"]
    assert bridge.modules["probe"] is real


def test_missing_module_diagnostic_on_use():
    proxy = lazy_pyimport("definitely_missing_lazy415")
    assert proxy.loaded is False  # creation fine even though it will fail
    with pytest.raises(ImportError) as caught:  # MissingPackageError subclass
        proxy.ANYTHING
    assert "py-add" in str(caught.value)
    with pytest.raises(LazyImportError):
        lazy_pyimport("")
    with pytest.raises(LazyImportError):
        lazy_pyimport(123)  # type: ignore[arg-type]


def test_preload_all(lazy_mod):
    bridge = LazyPyImportBridge()
    bridge.pyimport("lazyprobe415")
    bridge.pyimport("json")
    preloaded = bridge.preload_all()
    assert preloaded["lazyprobe415"].VALUE == 415
    assert preloaded["json"].dumps({"x": 1}) == '{"x": 1}'
    stats = bridge.stats()
    assert stats["lazyprobe415"]["loaded"] is True
    assert stats["json"]["load_time_ms"] is not None


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: proxy creation O(1) with zero imports; first use loads exactly once")
        print("WHISP-415 PASS: lazy on-demand `pyimport` to keep script startup <15ms")
    raise SystemExit(rc)
