"""ATLAS-340: real-header IQ4_XS / Q6_K tensor slice verification on disk.

Acceptance: "confirms finite values, exact shape, and zero disk writes."

Real production GGUFs on this machine (a 12 GB IQ4_XS model, Q4_K_M / UD-Q4_K_XL models) are opened
through ``GgufTensorSource(packed_quants=True)``. Row slices of real IQ4_XS, Q6_K, Q5_K and Q4_K tensors are
taken as zero-copy views of the file mapping, dequantized by ATLAS's own dequantizers and compared with
llama.cpp's reference ``gguf.quants.dequantize`` (vendored gguf-py) - first, middle and last rows.

Proved for every slice:
  * finite values, exact (rows, ne0) shape, non-degenerate statistics, exact agreement with llama.cpp;
  * ZERO-COPY: the view's base object is the source's mmap and numpy's data pointer is exactly
    mmap_base + tensor_offset + row_offset (no intermediate buffer), and process memory stays far below file size;
  * ZERO WRITES: every write-capable I/O API is patched to record+refuse, the model directory is snapshotted
    (names/sizes/mtimes) before and after, and a private TEMP dir stays empty.
Synthetic GGUFs (random valid blocks, byte-exact headers) cover the same types in a controlled file.
Negative controls prove the guard, the snapshot and the pointer check can each fail.

Run:  python tests/test_real_iq4_slice.py   -> "ATLAS-340 PASS"        (or: python -m pytest tests/test_real_iq4_slice.py)
"""
from __future__ import annotations

import builtins
import contextlib
import gc
import io
import os
import shutil
import struct
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

WS = Path(__file__).resolve().parent.parent
PROJECTS = WS.parent
GGUF_PY = PROJECTS / "WhisperAgentPure" / "app" / "src" / "main" / "cpp" / "llama.cpp" / "gguf-py"
for p in (str(WS), str(GGUF_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402

from atlas.nocopy_audit import NoCopyAudit  # noqa: E402
from atlas.quant import ggml_types as gt  # noqa: E402
from atlas.quant import k_quants  # noqa: E402
from atlas.quant.i_quants import dequantize_iq4_xs  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

try:
    from gguf import GGMLQuantizationType as RefQ  # noqa: E402
    from gguf.quants import dequantize as ref_dequantize  # noqa: E402
    HAVE_REF = True
except Exception:  # pragma: no cover
    HAVE_REF = False

MODELS = PROJECTS / "Models"
REAL_MODELS = [
    MODELS / "Devstral-Small-2-24B-Instruct-abliterated.IQ4_XS.gguf",   # IQ4_XS, Q6_K, Q5_K
    MODELS / "qwen3.5-9b-ud-q4-k-xl.gguf",                              # Q4_K, Q5_K, Q6_K mix
    MODELS / "Mellum2-12B-A2.5B-Thinking-Q4_K_M.gguf",                   # Q4_K_M
]
TYPES = ("IQ4_XS", "Q6_K", "Q5_K", "Q4_K")
TOL = 1e-6
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC


def ours(dtype: str, raw, n_elements: int) -> np.ndarray:
    if dtype == "IQ4_XS":
        return dequantize_iq4_xs(raw, n_elements)
    return k_quants.dequantize(raw, dtype)


def reference(dtype: str, rows_bytes: np.ndarray) -> np.ndarray:
    return ref_dequantize(rows_bytes, getattr(RefQ, dtype))


class WriteAttempt(PermissionError):
    pass


class WriteGuard(contextlib.AbstractContextManager):
    """Record and refuse every write-capable Python I/O call."""

    def __init__(self) -> None:
        self.attempts: list[str] = []
        self._stack = contextlib.ExitStack()

    def __enter__(self) -> "WriteGuard":
        real_open, real_os_open = builtins.open, os.open

        def guarded_open(file, mode="r", *a, **k):
            if isinstance(mode, str) and any(c in mode for c in "wax+"):
                self.attempts.append(f"open({file!s}, {mode!r})")
                raise WriteAttempt("write blocked: open")
            return real_open(file, mode, *a, **k)

        def guarded_os_open(path, flags, *a, **k):
            if flags & _WRITE_FLAGS:
                self.attempts.append(f"os.open({path!s})")
                raise WriteAttempt("write blocked: os.open")
            return real_os_open(path, flags, *a, **k)

        def deny(label):
            def f(*a, **k):
                self.attempts.append(f"{label}{tuple(str(x) for x in a[:2])}")
                raise WriteAttempt(f"write blocked: {label}")
            return f

        enter = self._stack.enter_context
        enter(mock.patch.object(builtins, "open", guarded_open))
        enter(mock.patch.object(io, "open", guarded_open))
        enter(mock.patch.object(os, "open", guarded_os_open))
        for mod, names in ((os, ("mkdir", "makedirs", "remove", "unlink", "rename", "replace", "rmdir", "link", "symlink", "utime", "truncate")),
                           (shutil, ("copyfile", "copy", "copy2", "copytree", "move", "rmtree"))):
            for n in names:
                enter(mock.patch.object(mod, n, deny(f"{mod.__name__}.{n}")))
        return self

    def __exit__(self, *exc) -> None:
        self._stack.close()


def private_memory_mb() -> float | None:
    try:
        import psutil

        info = psutil.Process().memory_info()
        return getattr(info, "private", info.rss) / 2**20
    except Exception:  # noqa: BLE001
        return None


def pick_slices(rows: int) -> list[tuple[int, int]]:
    """First, middle and last 3 rows of a tensor."""
    n = min(3, rows)
    spots = {0, max(0, rows // 2 - 1), max(0, rows - n)}
    return [(r, n) for r in sorted(spots)]


def verify_slice(case: unittest.TestCase, src: GgufTensorSource, name: str, r0: int, n_rows: int, mmap_base: int) -> dict:
    info = next(t for t in src.list_tensors() if t.name == name)
    lay = src.packed_layout(name)
    ne0 = info.shape[0]
    row_bytes = lay["blocks_per_row"] * lay["block_bytes"]
    start, end = src.tensor_byte_range(name)
    case.assertEqual(end - start, gt.tensor_nbytes(info.shape, info.dtype), f"{name}: byte range != ggml_types size")
    case.assertEqual(lay["rows"] * row_bytes, end - start)

    view = src.read_tensor_view(name)[r0 * row_bytes:(r0 + n_rows) * row_bytes]
    arr = None
    flat = None
    try:
        case.assertIs(view.obj, src._mmap, f"{name}: slice is not a view of the file mapping")  # zero-copy (1)
        case.assertTrue(view.readonly)
        arr = np.frombuffer(view, dtype=np.uint8)
        ptr = arr.__array_interface__["data"][0]
        case.assertEqual(ptr, mmap_base + start + r0 * row_bytes, f"{name}: data pointer is not mmap+offset")  # zero-copy (2)
        flat = ours(info.dtype, arr, n_rows * ne0)
        case.assertEqual(flat.shape, (n_rows * ne0,))
        mine = flat.reshape(n_rows, ne0)                                    # exact shape
        case.assertEqual(mine.shape, (n_rows, ne0))
        case.assertTrue(np.isfinite(mine).all(), f"{name} rows {r0}+{n_rows}: non-finite values")
        case.assertGreater(float(mine.std()), 0.0, f"{name}: degenerate (constant) slice")
        case.assertLess(float(np.abs(mine).max()), 1e3, f"{name}: implausible magnitude")
        ref = reference(info.dtype, arr.reshape(n_rows, row_bytes))
        case.assertEqual(ref.shape, mine.shape)
        diff = float(np.abs(mine - ref).max())
        case.assertLessEqual(diff, TOL, f"{name} rows {r0}+{n_rows}: differs from llama.cpp reference by {diff}")
        return {"dtype": info.dtype, "elements": mine.size, "diff": diff}
    finally:
        del arr, flat
        view.release()


@unittest.skipUnless(HAVE_REF, "vendored llama.cpp gguf-py reference not importable")
class RealGgufSlices(unittest.TestCase):
    def setUp(self) -> None:
        self.models = [p for p in REAL_MODELS if p.is_file()]
        if not self.models:
            self.skipTest("no real GGUF models on this machine")
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.scratch = Path(self._tmp.name)

    def tearDown(self) -> None:
        gc.collect()
        self._tmp.cleanup()

    def test_real_tensor_slices_match_reference_with_zero_copy_and_zero_writes(self) -> None:
        covered: dict[str, int] = {}
        mem_before = private_memory_mb()
        snapshots = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in self.models}
        listing = {d: sorted(os.listdir(d)) for d in {p.parent for p in self.models}}
        old_tmp = tempfile.tempdir
        tempfile.tempdir = str(self.scratch)
        try:
            with WriteGuard() as guard, NoCopyAudit(MODELS) as audit:
                for path in self.models:
                    src = GgufTensorSource(path, packed_quants=True)
                    try:
                        mmap_base = np.frombuffer(src._mmap, dtype=np.uint8).__array_interface__["data"][0]
                        by_type: dict[str, list] = {}
                        for t in src.list_tensors():
                            if t.dtype in TYPES and len(t.shape) == 2:
                                by_type.setdefault(t.dtype, []).append(t)
                        for dtype, ts in by_type.items():
                            for t in (ts[0], ts[len(ts) // 2], ts[-1]):
                                lay = src.packed_layout(t.name)
                                for r0, n in pick_slices(lay["rows"]):
                                    with self.subTest(file=path.name, tensor=t.name, dtype=dtype, row=r0):
                                        verify_slice(self, src, t.name, r0, n, mmap_base)
                                        covered[dtype] = covered.get(dtype, 0) + 1
                        gc.collect()
                    finally:
                        src.close()
        finally:
            tempfile.tempdir = old_tmp
        self.assertEqual(guard.attempts, [], f"write attempts: {guard.attempts}")                        # ZERO WRITES (1)
        self.assertTrue(audit.report.ok, audit.report.summary())                                          # (2)
        self.assertEqual((audit.report.added, audit.report.removed, audit.report.modified), ([], [], []))
        self.assertEqual({p: (p.stat().st_size, p.stat().st_mtime_ns) for p in self.models}, snapshots)   # (3)
        self.assertEqual({d: sorted(os.listdir(d)) for d in listing}, listing)
        self.assertEqual(os.listdir(self.scratch), [], "scratch TEMP dir was written to")                 # (4)
        for needed in ("IQ4_XS", "Q6_K"):
            self.assertGreaterEqual(covered.get(needed, 0), 3, f"too few real {needed} slices verified: {covered}")
        self.assertTrue({"Q5_K", "Q4_K"} & set(covered), f"no real Q4_K/Q5_K slice verified: {covered}")
        mem_after = private_memory_mb()
        biggest = max(p.stat().st_size for p in self.models) / 2**20
        if mem_before is not None and mem_after is not None:
            self.assertLess(mem_after - mem_before, 512, f"memory grew {mem_after - mem_before:.0f} MB; file is {biggest:.0f} MB")
        print(f"     real slices verified by dtype: {dict(sorted(covered.items()))}  (files: {[p.name for p in self.models]})")

    def test_opening_a_multi_gigabyte_model_is_header_only(self) -> None:
        import time

        big = max(self.models, key=lambda p: p.stat().st_size)
        before = private_memory_mb()
        t0 = time.perf_counter()
        src = GgufTensorSource(big, packed_quants=True)
        elapsed = time.perf_counter() - t0
        try:
            self.assertGreater(len(src.list_tensors()), 100)
            self.assertLess(elapsed, 10.0, f"open took {elapsed:.1f}s - looks like it read the file")
            after = private_memory_mb()
            if before is not None and after is not None:
                self.assertLess(after - before, 256, f"open grew memory by {after - before:.0f} MB")
        finally:
            src.close()

    def test_strict_mode_still_refuses_quants_but_packed_mode_serves_them(self) -> None:
        path = next(p for p in self.models if "IQ4_XS" in p.name) if any("IQ4_XS" in p.name for p in self.models) else self.models[0]
        from atlas.errors import UnsupportedDtypeError

        with self.assertRaises(UnsupportedDtypeError) as cm:
            GgufTensorSource(path)  # default = strict ATLAS-056 behaviour
        self.assertEqual(cm.exception.code, "UNSUPPORTED_DTYPE")
        with GgufTensorSource(path, packed_quants=True) as src:
            self.assertGreater(len(src.list_tensors()), 0)


def _build_gguf(path: Path, specs: list[tuple[str, tuple[int, ...], str]], seed: int) -> dict[str, bytes]:
    """Byte-exact GGUF v3 with random but VALID packed blocks (finite fp16 scales). Returns tensor payloads."""
    rng = np.random.default_rng(seed)
    align = 32
    # f16 scale fields to randomize (byte offsets of each fp16 within a block)
    f16_fields = {"IQ4_XS": (0,), "Q6_K": (208,), "Q4_K": (0, 2), "Q5_K": (0, 2)}

    def s(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    infos, payloads, blobs, off = b"", {}, [], 0
    for name, ne, dt in specs:
        n = gt.tensor_nbytes(ne, dt)
        buf = rng.integers(0, 256, size=n, dtype=np.uint8)
        bs = gt.get_type(dt).type_size
        blocks = buf.reshape(-1, bs)
        for f in f16_fields[dt]:
            vals = rng.uniform(0.001, 0.05, size=blocks.shape[0]).astype(np.float16)
            blocks[:, f:f + 2] = vals.view(np.uint8).reshape(-1, 2)
        pad = (-off) % align
        off += pad
        infos += s(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", d) for d in ne) + struct.pack("<I", gt.get_type(dt).id) + struct.pack("<Q", off)
        blobs.append(b"\x00" * pad + buf.tobytes())
        payloads[name] = buf.tobytes()
        off += n
    kv = s("general.architecture") + struct.pack("<I", 8) + s("llama")
    head = b"GGUF" + struct.pack("<IQQ", 3, len(specs), 1) + kv + infos
    head += b"\x00" * ((-len(head)) % align)
    path.write_bytes(head + b"".join(blobs))
    return payloads


@unittest.skipUnless(HAVE_REF, "vendored llama.cpp gguf-py reference not importable")
class SyntheticGgufSlices(unittest.TestCase):
    def test_synthetic_iq4_xs_q6_k_q4_k_q5_k_headers(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            path = Path(t) / "synthetic_quants.gguf"
            specs = [("a.iq4xs", (768, 5), "IQ4_XS"), ("b.q6k", (512, 7), "Q6_K"), ("c.q4k", (1024, 3), "Q4_K"), ("d.q5k", (256, 9), "Q5_K")]
            payloads = _build_gguf(path, specs, seed=340)
            size_before = (path.stat().st_size, path.stat().st_mtime_ns)
            with WriteGuard() as guard:
                src = GgufTensorSource(path, packed_quants=True)
                try:
                    mmap_base = np.frombuffer(src._mmap, dtype=np.uint8).__array_interface__["data"][0]
                    for name, ne, dt in specs:
                        info = next(x for x in src.list_tensors() if x.name == name)
                        self.assertEqual((info.dtype, info.shape), (dt, ne))
                        self.assertEqual(bytes(src.read_tensor_view(name)), payloads[name], f"{name}: exact bytes")
                        rows = ne[1]
                        for r0, n in pick_slices(rows):
                            verify_slice(self, src, name, r0, n, mmap_base)
                        # whole tensor too
                        verify_slice(self, src, name, 0, rows, mmap_base)
                finally:
                    src.close()
            self.assertEqual(guard.attempts, [])
            self.assertEqual((path.stat().st_size, path.stat().st_mtime_ns), size_before)
            self.assertEqual(os.listdir(t), ["synthetic_quants.gguf"])

    def test_misaligned_row_length_is_rejected_at_open(self) -> None:
        from atlas.errors import InvalidModelError

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            path = Path(t) / "bad.gguf"
            _build_gguf(path, [("w", (256, 2), "Q6_K")], seed=1)
            raw = bytearray(path.read_bytes())
            i = raw.index(struct.pack("<Q", 256))
            raw[i:i + 8] = struct.pack("<Q", 250)  # ne0 no longer a whole Q6_K block
            path.write_bytes(bytes(raw))
            with self.assertRaises(InvalidModelError):
                GgufTensorSource(path, packed_quants=True)
            os.remove(path)  # rejected file must not stay mapped (Windows)


class Controls(unittest.TestCase):
    """Negative controls: each safeguard above can actually fail."""

    def test_guard_snapshot_and_pointer_checks_can_fail(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            root = Path(t)
            f = root / "m.gguf"
            f.write_bytes(os.urandom(4096))
            with WriteGuard() as g:
                with self.assertRaises(WriteAttempt):
                    shutil.copyfile(f, root / "copy.bin")
                with self.assertRaises(WriteAttempt):
                    (root / "x.json").write_text("{}")
            self.assertEqual(len(g.attempts), 2)
            with NoCopyAudit(root) as a:
                shutil.copyfile(f, root / "dup.gguf")
            self.assertFalse(a.report.ok)
            # a copying implementation has a different data pointer than mmap_base+offset
            import mmap

            with f.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                base = np.frombuffer(mm, dtype=np.uint8).__array_interface__["data"][0]
                copied = np.frombuffer(bytes(memoryview(mm)[64:128]), dtype=np.uint8)
                self.assertNotEqual(copied.__array_interface__["data"][0], base + 64)
                del copied

    @unittest.skipUnless(HAVE_REF, "reference unavailable")
    def test_reference_comparison_catches_a_corrupted_dequantizer(self) -> None:
        rng = np.random.default_rng(5)
        raw = rng.integers(0, 256, size=136 * 2, dtype=np.uint8)
        raw.reshape(2, 136)[:, 0:2] = np.array([0.01, 0.02], dtype=np.float16).view(np.uint8).reshape(2, 2)
        good = dequantize_iq4_xs(raw, 512)
        ref = reference("IQ4_XS", raw.reshape(2, 136)).reshape(-1)
        self.assertLessEqual(float(np.abs(good - ref).max()), TOL)
        bad = good.copy()
        bad[17] += 0.001
        self.assertGreater(float(np.abs(bad - ref).max()), TOL)


def main() -> int:
    if not HAVE_REF:
        print("ATLAS-340 SKIP (llama.cpp gguf-py reference not importable; nothing verified)")
        return 2
    suite = unittest.TestSuite()
    for cls in (RealGgufSlices, SyntheticGgufSlices, Controls):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    ok = result.wasSuccessful() and not result.skipped and result.testsRun >= 7
    print(f"ATLAS-340 {'PASS' if ok else 'FAIL'} ({result.testsRun} tests, {len(result.skipped)} skipped)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
