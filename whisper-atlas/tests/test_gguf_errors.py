"""ATLAS-056: GGUF unsupported-quant error UX test.

Acceptance: a synthetic IQ1_S tensor yields a typed AtlasError (UNSUPPORTED_DTYPE)
that carries the exact tensor name and dtype.

Synthetic GGUF v3 files are written byte-for-byte into a temp dir (a few hundred
bytes each, no model weights are copied). The real golden fixtures are only read.

Run:  python tests/test_gguf_errors.py   -> prints "ATLAS-056 PASS"
      python -m pytest tests/test_gguf_errors.py
"""
from __future__ import annotations

import ctypes
import gc
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))

from atlas.errors import AtlasError, InvalidModelError, UnsupportedDtypeError  # noqa: E402
from atlas.sources import gguf_source  # noqa: E402
from atlas.sources.gguf_source import (  # noqa: E402
    _GGML_UNSUPPORTED_NAMES,
    GgufTensorSource,
    GgufUnsupportedDtypeError,
)

FIXTURES = WS / "fixtures" / "golden_llama_tiny"

# GGML type ids / (block_size, type_size) for the supported types used in synthetic files.
F32, Q4_0, Q8_0, IQ1_S = 0, 2, 8, 19
_SUPPORTED_SIZES = {F32: (1, 4), Q4_0: (32, 18), Q8_0: (32, 34)}


def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def build_gguf(tensors: list[tuple[str, tuple[int, ...], int]]) -> bytes:
    """Build a real GGUF v3 file. tensors = [(name, shape, ggml_type)].

    Data for supported types is sized exactly; unsupported types get 64 zero bytes
    (the reader must reject them by type before it ever needs their size).
    """
    align = 32
    kv = _s("general.architecture") + struct.pack("<I", 8) + _s("llama")
    infos = b""
    blobs: list[bytes] = []
    offset = 0
    for name, shape, gtype in tensors:
        if gtype in _SUPPORTED_SIZES:
            bs, ts = _SUPPORTED_SIZES[gtype]
            numel = 1
            for d in shape:
                numel *= d
            nbytes = (numel // bs) * ts
        else:
            nbytes = 64
        pad = (-offset) % align
        offset += pad
        infos += _s(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape)
        infos += struct.pack("<I", gtype) + struct.pack("<Q", offset)
        blobs.append(b"\x00" * pad + b"\x00" * nbytes)
        offset += nbytes
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", 1)
    head = header + kv + infos
    head += b"\x00" * ((-len(head)) % align)
    return head + b"".join(blobs)


def _handle_count() -> int | None:
    if os.name != "nt":
        try:
            return len(os.listdir("/proc/self/fd"))
        except OSError:
            return None
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.GetProcessHandleCount.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    k32.GetProcessHandleCount.restype = ctypes.c_int
    n = ctypes.c_ulong()
    return int(n.value) if k32.GetProcessHandleCount(k32.GetCurrentProcess(), ctypes.byref(n)) else None


class UnsupportedQuantErrorUX(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        gc.collect()
        self._tmp.cleanup()

    def write(self, name: str, tensors) -> Path:
        p = self.root / name
        p.write_bytes(build_gguf(tensors))
        return p

    # -- acceptance --------------------------------------------------------------
    def test_iq1_s_raises_typed_unsupported_dtype_with_exact_name_and_dtype(self) -> None:
        p = self.write("iq1s.gguf", [("blk.0.attn_q.weight", (256,), IQ1_S)])
        with self.assertRaises(UnsupportedDtypeError) as cm:
            GgufTensorSource(p)
        exc = cm.exception
        self.assertIsInstance(exc, AtlasError)
        self.assertIsInstance(exc, GgufUnsupportedDtypeError)
        self.assertEqual(exc.code, "UNSUPPORTED_DTYPE")
        self.assertEqual(exc.subsystem, "DTYPE")
        self.assertEqual(exc.tensor, "blk.0.attn_q.weight")
        self.assertEqual(exc.dtype, "IQ1_S")
        self.assertEqual(exc.ggml_type, 19)

    def test_message_is_clear_single_line_and_names_tensor_dtype_code(self) -> None:
        p = self.write("iq1s.gguf", [("blk.0.attn_q.weight", (256,), IQ1_S)])
        with self.assertRaises(UnsupportedDtypeError) as cm:
            GgufTensorSource(p)
        text = str(cm.exception)
        for needle in ("UNSUPPORTED_DTYPE", "'blk.0.attn_q.weight'", "'IQ1_S'", "19", "iq1s.gguf"):
            self.assertIn(needle, text)
        self.assertNotIn("\n", text)
        self.assertNotIn("KeyError", text)
        self.assertEqual(cm.exception.cause, text.split("UNSUPPORTED_DTYPE: ", 1)[1])

    def test_reports_the_offending_tensor_not_a_healthy_one(self) -> None:
        p = self.write(
            "mixed.gguf",
            [("tok_embd.weight", (4,), F32), ("blk.3.ffn_down.weight", (256,), IQ1_S), ("output.weight", (32,), Q8_0)],
        )
        with self.assertRaises(GgufUnsupportedDtypeError) as cm:
            GgufTensorSource(p)
        self.assertEqual(cm.exception.tensor, "blk.3.ffn_down.weight")
        self.assertNotIn("tok_embd.weight", str(cm.exception))

    def test_first_unsupported_tensor_in_file_order_is_reported(self) -> None:
        p = self.write("two.gguf", [("a.weight", (256,), 12), ("b.weight", (256,), IQ1_S)])
        with self.assertRaises(GgufUnsupportedDtypeError) as cm:
            GgufTensorSource(p)
        self.assertEqual((cm.exception.tensor, cm.exception.dtype), ("a.weight", "Q4_K"))

    def test_every_named_unsupported_quant_maps_to_its_own_name(self) -> None:
        self.assertIn(19, _GGML_UNSUPPORTED_NAMES)
        for type_id, dtype in sorted(_GGML_UNSUPPORTED_NAMES.items()):
            p = self.write(f"t{type_id}.gguf", [(f"w{type_id}", (256,), type_id)])
            with self.assertRaises(GgufUnsupportedDtypeError, msg=dtype) as cm:
                GgufTensorSource(p)
            self.assertEqual((cm.exception.dtype, cm.exception.tensor), (dtype, f"w{type_id}"))

    def test_unknown_type_id_gets_explicit_placeholder_not_a_crash(self) -> None:
        p = self.write("unk.gguf", [("mystery.weight", (8,), 99)])
        with self.assertRaises(GgufUnsupportedDtypeError) as cm:
            GgufTensorSource(p)
        self.assertEqual(cm.exception.dtype, "GGML_TYPE_99")
        self.assertIn("'GGML_TYPE_99'", str(cm.exception))

    # -- not a blanket rejection (negative controls) ---------------------------------
    def test_supported_quants_still_load_from_synthetic_file(self) -> None:
        p = self.write("ok.gguf", [("a", (4,), F32), ("b", (64,), Q4_0), ("c", (32,), Q8_0)])
        with GgufTensorSource(p) as src:
            got = {t.name: t.dtype for t in src.list_tensors()}
        self.assertEqual(got, {"a": "F32", "b": "Q4_0", "c": "Q8_0"})

    def test_golden_fixtures_still_load(self) -> None:
        for fx in ("model_f32.gguf", "model_q8_0.gguf"):
            with GgufTensorSource(FIXTURES / fx) as src:
                self.assertGreater(len(src.list_tensors()), 0, fx)

    def test_other_corruption_is_still_invalid_model_not_unsupported_dtype(self) -> None:
        for fx in ("bad_magic.gguf", "truncated.gguf"):
            with self.assertRaises(InvalidModelError, msg=fx) as cm:
                GgufTensorSource(FIXTURES / "corrupt" / fx)
            self.assertNotIsInstance(cm.exception, UnsupportedDtypeError)
        # Q8_0 is a supported dtype, but 33 elements is not a multiple of its 32-element block.
        p = self.root / "badblock.gguf"
        p.write_bytes(build_gguf([("x", (33,), Q8_0)]))
        with self.assertRaises(InvalidModelError) as cm:
            GgufTensorSource(p)
        self.assertNotIsInstance(cm.exception, UnsupportedDtypeError)
        self.assertEqual(cm.exception.code, "INVALID_MODEL")
        self.assertIn("block_size", str(cm.exception.cause))  # detail lives in .cause for this error type

    # -- error path must not leak the file ---------------------------------------------
    def test_rejected_file_is_unlocked_immediately(self) -> None:
        p = self.write("lock.gguf", [("blk.0.attn_q.weight", (256,), IQ1_S)])
        with self.assertRaises(GgufUnsupportedDtypeError):
            GgufTensorSource(p)
        os.remove(p)  # PermissionError on Windows if the mmap/handle leaked
        self.assertFalse(p.exists())

    def test_100_rejected_opens_leak_no_os_handles(self) -> None:
        p = self.write("leak.gguf", [("w", (256,), IQ1_S)])

        def once() -> None:
            try:
                GgufTensorSource(p)
            except GgufUnsupportedDtypeError:
                pass

        for _ in range(5):
            once()
        gc.collect()
        before = _handle_count()
        for _ in range(100):
            once()
        gc.collect()
        after = _handle_count()
        if before is None:
            self.skipTest("handle counting unavailable")
        self.assertLessEqual(after, before, f"handles grew {before} -> {after}")

    def test_module_exposes_no_fake_support_for_iq1_s(self) -> None:
        self.assertNotIn(19, gguf_source._GGML_TYPES)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(UnsupportedQuantErrorUX)
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    if result.wasSuccessful() and result.testsRun >= 12:
        print(f"ATLAS-056 PASS ({result.testsRun} tests)")
        return 0
    print("ATLAS-056 FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
