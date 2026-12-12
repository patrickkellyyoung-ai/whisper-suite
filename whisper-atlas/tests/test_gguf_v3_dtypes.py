"""ATLAS-305: GGUF tensor reader exposes K-quant / I-quant / ternary tensors as packed read-only mmap views.

Acceptance: opens REAL K-quant and I-quant GGUF headers from disk and verifies exact byte ranges.  The proof of
exactness is structural: if any block size were off by one byte, tensors would no longer tile the data section,
so we require (a) every tensor's size to equal an independently derived ``block_*`` struct size formula,
(b) tensors sorted by offset to be contiguous up to alignment padding, and (c) the end of the last tensor,
rounded up to the alignment, to equal the file size.

Run: python tests/test_gguf_v3_dtypes.py   (also valid under pytest; prints "ATLAS-305 PASS")
"""
from __future__ import annotations

import math
import struct
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas.errors import InvalidModelError  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource, GgufUnsupportedDtypeError  # noqa: E402

MODELS = Path(r"C:\Users\Kelly\Desktop\Projects\Models")
K_CANDIDATES = [MODELS / "whisper-v5-13b-A5B-agentic-q4_k_m.gguf", MODELS / "Mellum2-12B-A2.5B-Thinking-Q4_K_M.gguf",
                MODELS / "qwen3.5-9b-ud-q4-k-xl.gguf"]
I_CANDIDATES = [MODELS / "Devstral-Small-2-24B-Instruct-abliterated.IQ4_XS.gguf",
                MODELS / "Huihui-Qwen3.8-27B-abliterated-UD-IQ4_XS.gguf", MODELS / "gemma-4-26B-A4B-it-abliterated.IQ4_XS.gguf"]

# --- independent derivation of ggml block struct sizes (llama.cpp ggml-common.h field layouts) -----------------
QK_K = 256
FORMULA = {  # id: (name, elements per block, bytes per block)
    10: ("Q2_K", QK_K, QK_K // 16 + QK_K // 4 + 2 * 2),
    11: ("Q3_K", QK_K, QK_K // 8 + QK_K // 4 + 12 + 2),
    12: ("Q4_K", QK_K, 2 * 2 + 12 + QK_K // 2),
    13: ("Q5_K", QK_K, 2 * 2 + 12 + QK_K // 8 + QK_K // 2),
    14: ("Q6_K", QK_K, QK_K // 2 + QK_K // 4 + QK_K // 16 + 2),
    15: ("Q8_K", QK_K, 4 + QK_K + (QK_K // 16) * 2),
    16: ("IQ2_XXS", QK_K, 2 + (QK_K // 8) * 2),
    17: ("IQ2_XS", QK_K, 2 + (QK_K // 8) * 2 + QK_K // 32),
    18: ("IQ3_XXS", QK_K, 2 + 3 * (QK_K // 8)),
    19: ("IQ1_S", QK_K, 2 + QK_K // 8 + QK_K // 16),
    20: ("IQ4_NL", 32, 2 + 32 // 2),
    21: ("IQ3_S", QK_K, 2 + QK_K // 4 + QK_K // 32 + QK_K // 8 + QK_K // 64),
    22: ("IQ2_S", QK_K, 2 + QK_K // 4 + QK_K // 32 + QK_K // 32),
    23: ("IQ4_XS", QK_K, 2 + 2 + QK_K // 64 + QK_K // 2),
    29: ("IQ1_M", QK_K, QK_K // 8 + QK_K // 16 + QK_K // 32),
    34: ("TQ1_0", QK_K, (QK_K - 4 * QK_K // 64) // 5 + QK_K // 64 + 2),
    35: ("TQ2_0", QK_K, QK_K // 4 + 2),
}
BY_NAME = {v[0]: (v[1], v[2]) for v in FORMULA.values()}
PLAIN = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22),
         "Q5_1": (32, 24), "Q8_0": (32, 34), "Q8_1": (32, 36), "I8": (1, 1), "I16": (1, 2), "I32": (1, 4),
         "I64": (1, 8), "F64": (1, 8)}


def expected_nbytes(dtype: str, shape) -> int:
    block, size = BY_NAME.get(dtype) or PLAIN[dtype]
    numel = math.prod(shape)
    assert numel % block == 0
    return numel // block * size


def verify_file(tc: unittest.TestCase, path: Path) -> Counter:
    """Open one real GGUF in packed mode and check every tensor's byte range exactly."""
    with GgufTensorSource(path, packed_quants=True) as src:
        file_size = path.stat().st_size
        align = int(src.metadata().get("general.alignment", 32))
        tensors = src.list_tensors()
        tc.assertGreater(len(tensors), 50, path.name)
        counts: Counter = Counter()
        spans = []
        for t in tensors:
            counts[t.dtype] += 1
            want = expected_nbytes(t.dtype, t.shape)
            tc.assertEqual(t.nbytes, want, f"{path.name}:{t.name} {t.dtype} {t.shape}")
            start, end = src.tensor_byte_range(t.name)
            tc.assertEqual((start, end), (t.offset, t.offset + want))
            view = src.read_tensor_view(t.name)
            tc.assertTrue(view.readonly, "packed view must be read-only")
            tc.assertEqual(len(view), want)
            tc.assertIs(view.obj, src._mmap, "view must alias the mmap (zero copy)")
            with tc.assertRaises(TypeError):
                view[0] = 1
            view.release()  # exported views would block closing the mmap
            spans.append((start, end, t.name))
        spans.sort()
        # tensors tile the data section: next start == previous end rounded up to the alignment
        for (s0, e0, n0), (s1, e1, n1) in zip(spans, spans[1:]):
            tc.assertEqual(s1, -(-e0 // align) * align, f"gap/overlap between {n0} and {n1} in {path.name}")
        tc.assertEqual(spans[0][0] % align, 0)
        tc.assertEqual(-(-spans[-1][1] // align) * align, file_size, f"{path.name}: tensors do not end at EOF")
        return counts


class RealFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k_files = [p for p in K_CANDIDATES if p.exists()]
        cls.i_files = [p for p in I_CANDIDATES if p.exists()]

    def test_real_k_quant_and_i_quant_files_are_present(self):
        self.assertTrue(self.k_files, f"no real K-quant GGUF found among {[p.name for p in K_CANDIDATES]}")
        self.assertTrue(self.i_files, f"no real I-quant GGUF found among {[p.name for p in I_CANDIDATES]}")

    def test_real_k_quant_headers_exact_byte_ranges(self):
        for p in self.k_files[:2]:
            counts = verify_file(self, p)
            self.assertIn("Q4_K", counts, p.name)
            self.assertTrue({"Q6_K", "Q5_K", "Q8_0", "F32"} & set(counts), (p.name, dict(counts)))

    def test_real_i_quant_headers_exact_byte_ranges(self):
        for p in self.i_files[:2]:
            counts = verify_file(self, p)
            self.assertIn("IQ4_XS", counts, p.name)

    def test_strict_default_still_refuses_these_files(self):
        with self.assertRaises(GgufUnsupportedDtypeError) as cm:
            GgufTensorSource(self.k_files[0])
        self.assertEqual(cm.exception.code, "UNSUPPORTED_DTYPE")

    def test_first_blocks_hold_real_finite_scales(self):
        with GgufTensorSource(self.k_files[0], packed_quants=True) as src:
            name = next(t.name for t in src.list_tensors() if t.dtype == "Q4_K" and t.nbytes >= 144 * 64)
            v = bytes(src.read_tensor_view(name)[: 144 * 64])
            ds = [struct.unpack_from("<2e", v, i * 144) for i in range(64)]  # d, dmin of each Q4_K block
            self.assertTrue(all(math.isfinite(a) and math.isfinite(b) for a, b in ds))
            self.assertGreater(sum(1 for a, _ in ds if a != 0.0), 32)
        with GgufTensorSource(self.i_files[0], packed_quants=True) as src:
            name = next(t.name for t in src.list_tensors() if t.dtype == "IQ4_XS" and t.nbytes >= 136 * 64)
            v = bytes(src.read_tensor_view(name)[: 136 * 64])
            ds = [struct.unpack_from("<e", v, i * 136)[0] for i in range(64)]
            self.assertTrue(all(math.isfinite(a) for a in ds))
            self.assertGreater(sum(1 for a in ds if a != 0.0), 32)

    def test_packed_layout_and_descriptor_on_real_tensor(self):
        with GgufTensorSource(self.k_files[0], packed_quants=True) as src:
            t = next(t for t in src.list_tensors() if t.dtype == "Q4_K" and len(t.shape) == 2)
            lay = src.packed_layout(t.name)
            self.assertEqual((lay["block_size"], lay["block_bytes"]), (256, 144))
            self.assertEqual(lay["blocks_per_row"], t.shape[0] // 256)
            self.assertEqual(lay["rows"], t.shape[1])
            self.assertEqual(lay["n_blocks"] * 144, lay["nbytes"])
            d = src.quantization_descriptor(t.name)
            self.assertEqual((d["dtype"], d["ggml_type"], d["block_bytes"]), ("Q4_K", 12, 144))
            with self.assertRaises(GgufUnsupportedDtypeError) as cm:
                src.dequantize_tensor(t.name)   # decoding is a later ticket: must stay explicit, not fake
            self.assertEqual(cm.exception.ggml_type, 12)


def write_gguf(path: Path, tensors, align=32):
    """tensors: [(name, shape, ggml_type, nbytes)] -> synthetic GGUF v3 with zero-filled payloads."""
    def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1) + s("general.architecture") + struct.pack("<I", 8) + s("llama")
    off, infos, chunks = 0, b"", []
    for name, shape, gt, nb in tensors:
        infos += s(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape) + struct.pack("<IQ", gt, off)
        pad = (-nb) % align
        chunks.append(bytes(nb) + bytes(pad)); off += nb + pad
    head = hdr + infos
    head += bytes((-len(head)) % align)
    path.write_bytes(head + b"".join(chunks))


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_every_packed_type_has_the_exact_formula_size(self):
        specs = []
        for gid, (name, block, size) in FORMULA.items():
            specs.append((f"t.{name}", (block * 3, 2), gid, block * 3 * 2 // block * size))
        p = self.dir / "all.gguf"
        write_gguf(p, specs)
        with GgufTensorSource(p, packed_quants=True) as src:
            got = {t.name: t for t in src.list_tensors()}
            for gid, (name, block, size) in FORMULA.items():
                t = got[f"t.{name}"]
                self.assertEqual((t.dtype, t.nbytes), (name, 6 * size), name)
                self.assertEqual(len(src.read_tensor_view(t.name)), 6 * size)
                self.assertEqual(src.quantization_descriptor(t.name)["ggml_type"], gid)

    def test_strict_mode_rejects_each_packed_type(self):
        for gid, (name, block, size) in FORMULA.items():
            p = self.dir / f"{name}.gguf"
            write_gguf(p, [("w", (block, 1), gid, size)])
            with self.assertRaises(GgufUnsupportedDtypeError, msg=name) as cm:
                GgufTensorSource(p)
            self.assertEqual(cm.exception.ggml_type, gid)
            with GgufTensorSource(p, packed_quants=True) as src:
                self.assertEqual(src.list_tensors()[0].dtype, name)

    def test_first_dim_must_be_whole_blocks(self):
        p = self.dir / "bad.gguf"
        write_gguf(p, [("w", (300, 2), 12, 2 * 144)])
        with self.assertRaises(InvalidModelError):
            GgufTensorSource(p, packed_quants=True)

    def test_truncated_payload_rejected_not_silently_short(self):
        p = self.dir / "trunc.gguf"
        write_gguf(p, [("w", (256, 4), 12, 4 * 144)])
        p.write_bytes(p.read_bytes()[:-100])
        with self.assertRaises(InvalidModelError):
            GgufTensorSource(p, packed_quants=True)
        self.assertFalse(any(self.dir.glob("*.lock")))

    def test_mixed_file_plain_and_packed_types_coexist(self):
        p = self.dir / "mix.gguf"
        write_gguf(p, [("norm", (256,), 0, 1024), ("w", (256, 3), 14, 3 * 210), ("e", (64,), 8, 2 * 34)])
        with GgufTensorSource(p, packed_quants=True) as src:
            self.assertEqual({t.name: t.dtype for t in src.list_tensors()}, {"norm": "F32", "w": "Q6_K", "e": "Q8_0"})
            self.assertEqual(src.tensor_byte_range("w")[1] - src.tensor_byte_range("w")[0], 630)

    def test_unknown_type_id_still_rejected_in_packed_mode(self):
        p = self.dir / "unk.gguf"
        write_gguf(p, [("w", (256,), 77, 100)])
        with self.assertRaises(GgufUnsupportedDtypeError):
            GgufTensorSource(p, packed_quants=True)

    def test_views_are_read_only_and_unwritable(self):
        p = self.dir / "ro.gguf"
        write_gguf(p, [("w", (256,), 12, 144)])
        with GgufTensorSource(p, packed_quants=True) as src:
            v = src.read_tensor_view("w")
            self.assertTrue(v.readonly)
            with self.assertRaises(TypeError):
                v[0] = 1
            v.release()
            with self.assertRaises(KeyError):
                src.tensor_byte_range("nope")
            with self.assertRaises(KeyError):
                src.packed_layout("nope")


def main() -> int:
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if res.wasSuccessful() and not res.skipped:
        print(f"ATLAS-305 PASS ({res.testsRun} tests)")
        return 0
    print("ATLAS-305 FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
