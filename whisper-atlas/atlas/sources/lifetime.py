"""Reference-counted TensorSource lifetime manager (ATLAS-069).

One OS mmap/file handle per model path, shared by any number of leases. The
underlying source is closed only when the last lease is released, and only
after every tensor view handed out has been released (mmap.close() raises
BufferError while exported views exist).

    mgr = SourceLifetimeManager()
    with mgr.acquire(path) as lease:          # refcount +1
        with lease.view("blk.0.attn_q.weight") as v:   # tracked view
            data = v.memory[:16]
    # refcount hits 0 -> views released -> source.close() -> OS handles freed

If a caller leaks a derived slice of a view, close is *deferred* (not lost):
the source is parked in ``pending_close`` and retried by ``retry_pending()``
and on every later acquire/release.

Pass token on self-test: ATLAS-069 PASS
"""
from __future__ import annotations

import ctypes
import gc
import os
import sys
import tempfile
import threading
from typing import Any, Callable, Dict, List, Optional


class LifetimeError(RuntimeError):
    """Misuse of a released lease/view, or no opener for a path."""


def _key(path) -> str:
    return os.path.normcase(os.path.realpath(os.path.abspath(os.fspath(path))))


def default_opener(path: str):
    """Open a TensorSource by extension (lazy imports keep this module light)."""
    suffix = os.path.splitext(path)[1].lower()
    if suffix == ".gguf":
        from atlas.sources.gguf_source import GgufTensorSource

        return GgufTensorSource(path)
    if suffix == ".safetensors":
        from atlas.sources.safetensors_source import SafetensorsTensorSource  # type: ignore

        return SafetensorsTensorSource(path)
    raise LifetimeError(f"no TensorSource opener for {suffix or 'extensionless'!r} file: {path}")


class TrackedView:
    """A memoryview whose release is tracked by its lease."""

    def __init__(self, mv: memoryview, lease: "SourceLease") -> None:
        self._mv: Optional[memoryview] = mv
        self._lease = lease

    @property
    def memory(self) -> memoryview:
        if self._mv is None:
            raise LifetimeError("tensor view used after release")
        return self._mv

    @property
    def closed(self) -> bool:
        return self._mv is None

    def tobytes(self) -> bytes:
        return self.memory.tobytes()

    def release(self) -> None:
        mv, self._mv = self._mv, None
        if mv is not None:
            mv.release()
            self._lease._forget_view(self)

    def __enter__(self) -> "TrackedView":
        return self

    def __exit__(self, *_exc) -> None:
        self.release()


class SourceLease:
    """One reference to a shared source. Release exactly once (idempotent)."""

    def __init__(self, manager: "SourceLifetimeManager", key: str, source: Any) -> None:
        self._manager = manager
        self._key = key
        self._source = source
        self._views: List[TrackedView] = []
        self._released = False
        self._lock = threading.Lock()

    @property
    def released(self) -> bool:
        return self._released

    @property
    def source(self) -> Any:
        if self._released:
            raise LifetimeError("lease used after release")
        return self._source

    @property
    def active_views(self) -> int:
        return len(self._views)

    def view(self, name: str) -> TrackedView:
        src = self.source
        mv = src.read_tensor_view(name)
        tv = TrackedView(mv, self)
        with self._lock:
            self._views.append(tv)
        return tv

    def _forget_view(self, tv: TrackedView) -> None:
        with self._lock:
            if tv in self._views:
                self._views.remove(tv)

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
            views, self._views = list(self._views), []
        for tv in views:
            tv.release()
        self._manager._release(self._key)

    def __enter__(self) -> "SourceLease":
        return self

    def __exit__(self, *_exc) -> None:
        self.release()


class SourceLifetimeManager:
    def __init__(self, opener: Optional[Callable[[str], Any]] = None) -> None:
        self._opener = opener or default_opener
        self._lock = threading.RLock()
        self._entries: Dict[str, List[Any]] = {}  # key -> [source, refcount]
        self.pending_close: List[Any] = []
        self.opened_total = 0
        self.closed_total = 0

    # -- introspection ------------------------------------------------------
    def refcount(self, path) -> int:
        with self._lock:
            e = self._entries.get(_key(path))
            return e[1] if e else 0

    def open_sources(self) -> int:
        with self._lock:
            return len(self._entries)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "open_sources": len(self._entries),
                "total_refs": sum(e[1] for e in self._entries.values()),
                "pending_close": len(self.pending_close),
                "opened_total": self.opened_total,
                "closed_total": self.closed_total,
            }

    # -- core ---------------------------------------------------------------
    def acquire(self, path) -> SourceLease:
        key = _key(path)
        with self._lock:
            self._retry_pending_locked()
            entry = self._entries.get(key)
            if entry is None:
                source = self._opener(os.fspath(path))  # failure leaves no state behind
                entry = [source, 0]
                self._entries[key] = entry
                self.opened_total += 1
            entry[1] += 1
            return SourceLease(self, key, entry[0])

    def _release(self, key: str) -> None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return
            entry[1] -= 1
            if entry[1] > 0:
                return
            del self._entries[key]
            source = entry[0]
            self._close_source(source)
            self._retry_pending_locked()

    def _close_source(self, source: Any) -> None:
        try:
            source.close()
            self.closed_total += 1
        except BufferError:
            # A caller still holds a derived slice; keep the source and retry later.
            self.pending_close.append(source)

    def _retry_pending_locked(self) -> None:
        still: List[Any] = []
        for src in self.pending_close:
            try:
                src.close()
                self.closed_total += 1
            except BufferError:
                still.append(src)
        self.pending_close = still

    def retry_pending(self) -> int:
        """Retry deferred closes; returns how many are still pending."""
        with self._lock:
            self._retry_pending_locked()
            return len(self.pending_close)


# ----------------------------------------------------------------------------- self-test


def process_handle_count() -> Optional[int]:
    """Open OS handle count for this process (Windows handles / POSIX fds)."""
    if os.name == "nt":
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.GetProcessHandleCount.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        k32.GetProcessHandleCount.restype = ctypes.c_int
        n = ctypes.c_ulong()
        if not k32.GetProcessHandleCount(k32.GetCurrentProcess(), ctypes.byref(n)):
            return None
        return int(n.value)
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return None


class _MmapSource:
    """Minimal mmap-backed source (not a weight format) used to probe handle release."""

    def __init__(self, path: str) -> None:
        import mmap

        self.path = path
        self._fh = open(path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._mv = memoryview(self._mm)
        self.closed = False

    def read_tensor_view(self, name: str) -> memoryview:
        if self.closed:
            raise ValueError("source closed")
        return self._mv[0:4096]

    def close(self) -> None:
        if self.closed:
            return
        self._mv.release()  # may raise BufferError if slices outstanding (nothing is closed yet)
        self._mm.close()
        self._fh.close()
        self.closed = True


def _selftest() -> int:
    failures: List[str] = []

    def check(name: str, cond: bool) -> None:
        print(f"  [{'ok' if cond else 'FAIL'}] {name}")
        if not cond:
            failures.append(name)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        data = os.path.join(tmp, "blob.dat")
        with open(data, "wb") as f:
            f.write(os.urandom(64 * 1024))
        mgr = SourceLifetimeManager(opener=lambda p: _MmapSource(p))

        # refcount semantics -------------------------------------------------
        a, b, c = mgr.acquire(data), mgr.acquire(data), mgr.acquire(data)
        src = a.source
        check("one shared source, refcount 3", a.source is b.source is c.source and mgr.refcount(data) == 3 and mgr.opened_total == 1)
        a.release()
        b.release()
        check("source stays open while refs remain", mgr.refcount(data) == 1 and not src.closed)
        check("same file via different spelling shares the entry", mgr.refcount(os.path.join(tmp, ".", "BLOB.DAT" if os.name == "nt" else "blob.dat")) == 1)
        c.release()
        check("last release closes source and drops entry", src.closed and mgr.open_sources() == 0 and mgr.refcount(data) == 0)
        try:
            os.remove(data)
            deleted = True
        except OSError:
            deleted = False
        check("OS handle freed: file deletable after last release", deleted)
        with open(data, "wb") as f:
            f.write(os.urandom(64 * 1024))

        # misuse safety ------------------------------------------------------
        l1, l2 = mgr.acquire(data), mgr.acquire(data)
        l1.release()
        l1.release()
        check("double release is idempotent (peer unaffected)", mgr.refcount(data) == 1 and not l2.source.closed)
        try:
            l1.source
            check("released lease rejects use", False)
        except LifetimeError:
            check("released lease rejects use", True)
        l2.release()

        # views --------------------------------------------------------------
        lease = mgr.acquire(data)
        v1, v2 = lease.view("t"), lease.view("t")
        check("active views tracked", lease.active_views == 2 and len(v1.memory) == 4096)
        v1.release()
        check("view release decrements", lease.active_views == 1 and v1.closed)
        try:
            v1.memory
            check("released view rejects use", False)
        except LifetimeError:
            check("released view rejects use", True)
        s = lease.source
        lease.release()  # v2 still outstanding -> auto released
        check("lease release auto-releases outstanding views", v2.closed and s.closed and mgr.open_sources() == 0)

        # leaked derived slice -> deferred close, then recovered ---------------
        lease = mgr.acquire(data)
        tv = lease.view("t")
        leaked = tv.memory[0:8]  # caller keeps a derived slice
        s = lease.source
        lease.release()
        check("leaked slice defers close instead of crashing", not s.closed and mgr.stats()["pending_close"] == 1)
        leaked.release()
        check("retry_pending closes after slice released", mgr.retry_pending() == 0 and s.closed)

        # opener failure leaves no state --------------------------------------
        bad = SourceLifetimeManager(opener=lambda p: (_ for _ in ()).throw(OSError("boom")))
        try:
            bad.acquire(data)
        except OSError:
            pass
        check("opener failure leaves no entry", bad.open_sources() == 0 and bad.refcount(data) == 0)
        try:
            SourceLifetimeManager().acquire(os.path.join(tmp, "x.unknown"))
            check("unknown extension raises LifetimeError", False)
        except LifetimeError:
            check("unknown extension raises LifetimeError", True)

        # 200 load/unload cycles: synthetic source ----------------------------
        def _cycle() -> None:
            with mgr.acquire(data) as l_a, mgr.acquire(data) as l_b:
                with l_a.view("t") as v:
                    _ = v.memory[0]
                _ = l_b.view("t")  # left for lease release to clean up

        for _ in range(5):  # warm-up: lazy interpreter/OS allocations are not leaks
            _cycle()
        gc.collect()
        base = process_handle_count()
        for i in range(200):
            _cycle()
        gc.collect()
        after = process_handle_count()
        check(f"200 synthetic cycles: handles {base} -> {after}", base is not None and after <= base and mgr.stats()["open_sources"] == 0 and mgr.stats()["pending_close"] == 0)
        check("synthetic: opened_total == closed_total", mgr.opened_total == mgr.closed_total)

        # threads --------------------------------------------------------------
        errs: List[BaseException] = []

        def worker() -> None:
            try:
                for _ in range(25):
                    with mgr.acquire(data) as ls:
                        with ls.view("t") as vv:
                            _ = vv.memory[1]
            except BaseException as exc:  # noqa: BLE001
                errs.append(exc)

        ts = [threading.Thread(target=worker) for _ in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        check("8 threads x 25 cycles: no errors, refcount back to 0", not errs and mgr.refcount(data) == 0 and mgr.open_sources() == 0)
        try:
            os.remove(data)
            check("file deletable after thread storm", True)
        except OSError:
            check("file deletable after thread storm", False)

    # 200 cycles on the REAL golden GGUF via GgufTensorSource ---------------------
    fx = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "fixtures", "golden_llama_tiny", "model_f32.gguf"))
    if os.path.isfile(fx):
        sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
        real = SourceLifetimeManager()
        with real.acquire(fx) as probe:
            names = [t.name for t in probe.source.list_tensors()]
        def _real_cycle(i: int) -> None:
            with real.acquire(fx) as ls:
                with ls.view(names[i % len(names)]) as vw:
                    _ = bytes(vw.memory[:8])

        for i in range(5):
            _real_cycle(i)
        gc.collect()
        base = process_handle_count()
        for i in range(200):
            _real_cycle(i)
        gc.collect()
        after = process_handle_count()
        st = real.stats()
        check(
            f"200 real GGUF load/unload cycles: handles {base} -> {after}, open={st['open_sources']}, pending={st['pending_close']}",
            base is not None and after <= base and st["open_sources"] == 0 and st["pending_close"] == 0,
        )
    else:
        check("golden GGUF fixture present", False)

    if failures:
        print(f"ATLAS-069 FAIL: {failures}")
        return 1
    print("ATLAS-069 PASS")
    return 0


def main() -> int:
    return _selftest()


if __name__ == "__main__":
    sys.exit(main())
