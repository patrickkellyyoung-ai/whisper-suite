"""ATLAS-304: GGML dtype table verification.

Acceptance: "verifies all 25+ GGML types and rejects unknown type IDs cleanly."

Beyond unit checks, the byte-size calculator is validated against REAL GGUF files on this machine
(Q4_K / Q6_K / IQ4_XS / Q4_0 / Q8_0 / F16 / F32 production models). In a correct GGUF every tensor is
stored back to back, each padded to the alignment, so for consecutive tensors

    next.offset == this.offset + align_up(tensor_nbytes(this))

and the data section must end within one alignment of the last tensor. A single wrong block size
for any type present would break this on real files. Only headers are read (no weights).

Run:  python tests/test_ggml_types.py   or   python -m pytest tests/test_ggml_types.py
"""
from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))

from atlas.quant import ggml_types as gt  # noqa: E402

PROJECTS = WS.parent
REAL_FILES = [
    PROJECTS / "Models" / "qwen3.5-9b-ud-q4-k-xl.gguf",
    PROJECTS / "Models" / "Mellum2-12B-A2.5B-Thinking-Q4_K_M.gguf",
    PROJECTS / "Models" / "Devstral-Small-2-24B-Instruct-abliterated.IQ4_XS.gguf",
    PROJECTS / "Models" / "whisper-v5-13b-A5B-agentic-q4_k_m.gguf",
    PROJECTS / "Models Audio" / "LFM2.5-Audio-1.5B-Q4_0.gguf",
    PROJECTS / "Models Audio" / "LFM2.5-Audio-1.5B-Q8_0.gguf",
    PROJECTS / "Models Audio" / "LFM2.5-Audio-1.5B-F16.gguf",
    PROJECTS / "Models Audio" / "tiny-audio.Q8_0.gguf",
    PROJECTS / "OmniSys" / "bin" / "ComfyUI" / "ComfyUI" / "models" / "checkpoints" / "Wan2.1-T2V-1.3B-Q8_0.gguf",
    WS / "fixtures" / "golden_llama_tiny" / "model_f32.gguf",
    WS / "fixtures" / "golden_llama_tiny" / "model_q8_0.gguf",
]
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_gguf_header(path: Path) -> tuple[int, int, list[tuple[str, tuple[int, ...], int, int]], int]:
    """Independent GGUF v2/v3 header reader -> (alignment, data_start, [(name, ne, type, offset)], file_size)."""
    with path.open("rb") as f:
        def rd(fmt):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def rstr():
            return f.read(rd("<Q")).decode("utf-8", "replace")

        def skip(t):
            if t in _SCALARS:
                f.read(struct.calcsize(_SCALARS[t]))
            elif t == 8:
                rstr()
            elif t == 9:
                et, n = rd("<I"), rd("<Q")
                if et in _SCALARS:
                    f.seek(n * struct.calcsize(_SCALARS[et]), 1)
                else:
                    for _ in range(n):
                        skip(et)
            else:
                raise ValueError(f"bad kv type {t}")

        assert f.read(4) == b"GGUF", path
        assert rd("<I") in (2, 3)
        n_tensors, n_kv = rd("<Q"), rd("<Q")
        alignment = 32
        for _ in range(n_kv):
            key, t = rstr(), rd("<I")
            if key == "general.alignment":
                alignment = rd(_SCALARS[t])
            else:
                skip(t)
        tensors = []
        for _ in range(n_tensors):
            name = rstr()
            nd = rd("<I")
            ne = tuple(rd("<Q") for _ in range(nd))
            ttype, off = rd("<I"), rd("<Q")
            tensors.append((name, ne, ttype, off))
        data_start = gt.align_up(f.tell(), alignment)
    return alignment, data_start, tensors, path.stat().st_size


class TableTests(unittest.TestCase):
    def test_module_selftest_passes(self) -> None:
        self.assertEqual(gt._selftest(token=False), 0)

    def test_at_least_25_types_and_every_reference_geometry(self) -> None:
        self.assertGreaterEqual(len(gt.all_types()), 25)
        for tid, (name, bs, ts) in gt.REFERENCE_QUANT_SIZES.items():
            t = gt.get_type(tid)
            self.assertEqual((t.name, t.block_size, t.type_size), (name, bs, ts), tid)
            self.assertEqual(gt.get_type(name).id, tid)
            self.assertEqual(sum(b for _, b in t.layout), ts)

    def test_all_k_and_i_quants_present(self) -> None:
        for name in ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S",
                     "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS"):
            self.assertTrue(gt.get_type(name).quantized, name)

    def test_unknown_ids_rejected_cleanly(self) -> None:
        for bad in (-1, 4, 5, 31, 36, 43, 100, 2**40, "FOO", "", None, 1.5, True, (2,)):
            with self.assertRaises(gt.UnknownGgmlTypeError, msg=repr(bad)) as cm:
                gt.get_type(bad)
            self.assertEqual(cm.exception.code, "UNSUPPORTED_DTYPE")
            self.assertIsInstance(cm.exception, ValueError)

    def test_gaps_in_the_original_range_are_exactly_the_retired_ids(self) -> None:
        self.assertEqual({i for i in range(40) if not gt.is_known(i)}, set(gt.RETIRED_IDS))

    def test_row_alignment_is_per_row_not_per_tensor(self) -> None:
        with self.assertRaises(gt.GgmlTypeError):
            gt.tensor_nbytes((16, 2), "Q8_0")  # 32 elements total, but each row is half a block
        self.assertEqual(gt.tensor_nbytes((32, 1), "Q8_0"), 34)

    def test_bits_per_weight(self) -> None:
        self.assertEqual(gt.get_type("Q4_K").bits_per_weight, 4.5)
        self.assertEqual(gt.get_type("Q6_K").bits_per_weight, 6.5625)
        self.assertEqual(gt.get_type("IQ1_S").bits_per_weight, 1.5625)


class RealFileTests(unittest.TestCase):
    def test_byte_sizes_match_real_gguf_layouts(self) -> None:
        present = [p for p in REAL_FILES if p.is_file()]
        self.assertGreaterEqual(len(present), 3, "need real GGUF files to validate against")
        seen: dict[str, int] = {}
        for p in present:
            with self.subTest(file=p.name):
                alignment, data_start, tensors, size = read_gguf_header(p)
                self.assertGreater(len(tensors), 0)
                ordered = sorted(tensors, key=lambda t: t[3])
                for (name, ne, ttype, off), nxt in zip(ordered, ordered[1:]):
                    n = gt.validate_tensor_range(ne, ttype, off, size - data_start, alignment)
                    self.assertEqual(nxt[3], off + gt.align_up(n, alignment),
                                     f"{p.name}: {name} type {gt.get_type(ttype).name} ne={ne} -> {n} bytes, next tensor at wrong offset")
                    seen[gt.get_type(ttype).name] = seen.get(gt.get_type(ttype).name, 0) + 1
                name, ne, ttype, off = ordered[-1]
                n = gt.validate_tensor_range(ne, ttype, off, size - data_start, alignment)
                tail = size - (data_start + off + n)
                self.assertTrue(0 <= tail < alignment, f"{p.name}: {tail} unexplained trailing bytes after last tensor")
                seen[gt.get_type(ttype).name] = seen.get(gt.get_type(ttype).name, 0) + 1
        self.__class__.seen_types = seen

    def test_real_files_cover_the_important_formats(self) -> None:
        seen = getattr(self.__class__, "seen_types", None)
        if seen is None:
            self.test_byte_sizes_match_real_gguf_layouts()
            seen = self.__class__.seen_types
        for needed in ("F32", "F16", "Q4_K", "Q6_K"):
            self.assertIn(needed, seen, f"no real tensor of type {needed} was validated (saw {sorted(seen)})")
        print("     real tensors validated by type:", dict(sorted(seen.items())))

    def test_a_wrong_block_size_would_be_caught_by_the_real_file_check(self) -> None:
        """Negative control: corrupt Q6_K's type_size and the real-file layout check must fail."""
        p = next((q for q in REAL_FILES if q.is_file() and "q4-k-xl" in q.name), None)
        if p is None:
            self.skipTest("qwen3.5 Q4_K model not present")
        alignment, data_start, tensors, size = read_gguf_header(p)
        ordered = sorted(tensors, key=lambda t: t[3])
        good = gt.get_type("Q6_K")
        bad = gt.GgmlType(good.id, good.name, good.family, good.block_size, good.type_size + 2, good.layout)
        broke = 0
        for (name, ne, ttype, off), nxt in zip(ordered, ordered[1:]):
            if ttype == good.id:
                if nxt[3] != off + gt.align_up(bad.nbytes(ne), alignment):
                    broke += 1
        self.assertGreater(broke, 0, "no Q6_K tensor in this file; control proves nothing")


def main() -> int:
    suite = unittest.TestSuite()
    for cls in (TableTests, RealFileTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    ok = result.wasSuccessful() and not result.skipped and result.testsRun >= 10
    print(f"ATLAS-304 TESTS {'PASS' if ok else 'FAIL'} ({result.testsRun} tests, {len(result.skipped)} skipped)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
