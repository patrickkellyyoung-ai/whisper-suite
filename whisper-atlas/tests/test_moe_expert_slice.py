"""Tests for atlas/moe/expert_slice.py (ATLAS-363).

    python tests/test_moe_expert_slice.py   ->  ATLAS_363_EXPERT_SLICE PASS
(also runs under ``pytest tests/test_moe_expert_slice.py``).
"""
import contextlib
import importlib.util
import io
import mmap
import struct
import sys
import tempfile
import tracemalloc
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "atlas").is_dir():  # copied by the mutation harness
    ROOT = Path.home() / "Desktop" / "Projects" / "whisper_atlas"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SIBLING = Path(__file__).resolve().parent / "expert_slice.py"
if _SIBLING.is_file():  # mutation harness: exercise the mutated sibling under its real dotted name
    import atlas.moe  # noqa: F401

    _spec = importlib.util.spec_from_file_location("atlas.moe.expert_slice", str(_SIBLING))
    S = importlib.util.module_from_spec(_spec)
    sys.modules["atlas.moe.expert_slice"] = S
    _spec.loader.exec_module(S)
else:
    from atlas.moe import expert_slice as S
from atlas.quant.ggml_types import get_type  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

ALIGN = 32
TYPE_IDS = {"F32": 0, "Q8_0": 8, "Q4_K": 12}


def pattern(expert, nbytes):
    """Deterministic, expert-specific payload so a wrong offset can never match."""
    return ((expert * 7 + np.arange(nbytes, dtype=np.int64)) % 251).astype(np.uint8).tobytes()


def s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_moe_gguf(path, *, layers=2, experts=256, ff=2, d=256, dtype="F32", extra_dense=True):
    """Valid GGUF v3 holding stacked expert tensors in GGUF's ne order (in, out, n_experts)."""
    gt = get_type(dtype)
    tensors = []  # (name, ne, type_id, payload)
    for layer in range(layers):
        for kind, (in_f, out_f) in (("gate", (d, ff)), ("up", (d, ff)), ("down", (ff, d))):
            if in_f % gt.block_size:
                raise ValueError("fixture dims must be whole blocks")
            per = out_f * gt.row_size(in_f)
            payload = b"".join(pattern(e + 31 * layer + 5 * len(kind), per) for e in range(experts))
            tensors.append((f"blk.{layer}.ffn_{kind}_exps.weight", (in_f, out_f, experts), TYPE_IDS[dtype], payload))
    if extra_dense:
        tensors.append(("token_embd.weight", (4, 4), 0, struct.pack("<16f", *range(16))))
    kvs = [("general.architecture", 8, s("llama")), ("general.alignment", 4, struct.pack("<I", ALIGN))]
    head = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), len(kvs)))
    for key, vt, val in kvs:
        head += s(key) + struct.pack("<I", vt) + val
    offsets, cursor = [], 0
    for _, _, _, payload in tensors:
        cursor = (cursor + ALIGN - 1) // ALIGN * ALIGN
        offsets.append(cursor)
        cursor += len(payload)
    for (name, ne, tid, _), off in zip(tensors, offsets):
        head += s(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", n) for n in ne)
        head += struct.pack("<I", tid) + struct.pack("<Q", off)
    while len(head) % ALIGN:
        head += b"\0"
    body = bytearray()
    for (_, _, _, payload), off in zip(tensors, offsets):
        body += b"\0" * (off - len(body))
        body += payload
    Path(path).write_bytes(bytes(head) + bytes(body))


class _Tmp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory(prefix="atlas363_")
        cls.tmp = Path(cls._td.name)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()


class AllExpertsByteExactTests(_Tmp):
    """Acceptance: exact byte offset for expert 0..255, zero copies - on real GGUF files."""

    def check_dtype(self, dtype, d, ff, layers=2):
        path = self.tmp / f"moe_{dtype}.gguf"
        write_moe_gguf(path, layers=layers, experts=256, ff=ff, d=d, dtype=dtype)
        raw = path.read_bytes()
        gt = get_type(dtype)
        checked = {"experts": 0, "tensors": 0, "bytes": 0}
        with GgufTensorSource(path, packed_quants=True) as src:
            self.assertEqual(S.layers_with_experts(src), list(range(layers)))
            for layer in range(layers):
                for kind, sl in S.slice_layer(src, layer, n_experts=256).items():
                    name = S.expert_tensor_names(layer)[kind]
                    t_start, t_end = src.tensor_byte_range(name)
                    in_f, out_f = (d, ff) if kind != "down" else (ff, d)
                    expert_bytes = out_f * gt.row_size(in_f)
                    self.assertEqual((sl.n_experts, sl.expert_nbytes), (256, expert_bytes))
                    self.assertEqual(t_end - t_start, 256 * expert_bytes)
                    checked["tensors"] += 1
                    tensor_view = src.read_tensor_view(name)
                    tensor_addr = np.frombuffer(tensor_view, dtype=np.uint8).ctypes.data
                    tensor_view.release()
                    with sl:
                        for e in range(256):
                            start = t_start + e * expert_bytes          # independently computed offset
                            view = sl.view(e)
                            self.assertEqual(sl.file_offset(e), start, f"{dtype} L{layer} {kind} e{e}")
                            self.assertEqual(sl.byte_range(e), (e * expert_bytes, (e + 1) * expert_bytes))
                            self.assertEqual(bytes(view), raw[start:start + expert_bytes])      # same as the file
                            self.assertEqual(bytes(view), pattern(e + 31 * layer + 5 * len(kind), expert_bytes))
                            # zero copy: the view's memory IS the source memory
                            probe = np.frombuffer(view, dtype=np.uint8)
                            self.assertEqual(probe.ctypes.data, tensor_addr + e * expert_bytes)
                            self.assertTrue(view.readonly)
                            checked["experts"] += 1
                            checked["bytes"] += expert_bytes
                            del probe
                            view.release()
        return checked

    def test_f32_all_256_experts(self):
        r = self.check_dtype("F32", d=4, ff=2)
        self.assertEqual(r, {"experts": 256 * 3 * 2, "tensors": 6, "bytes": 256 * 3 * 2 * 2 * 4 * 4})

    def test_q8_0_all_256_experts(self):
        r = self.check_dtype("Q8_0", d=64, ff=32)
        self.assertEqual((r["experts"], r["tensors"]), (256 * 3 * 2, 6))
        self.assertEqual(r["bytes"], 256 * 3 * 2 * 32 * 68)  # every expert = 32 rows x 68 B (64 or 32 wide -> same bytes)

    def test_q4_k_all_256_experts_via_packed_quants(self):
        r = self.check_dtype("Q4_K", d=256, ff=256, layers=1)
        self.assertEqual((r["experts"], r["tensors"]), (256 * 3, 3))
        self.assertEqual(r["bytes"], 256 * 3 * 256 * 144)

    def test_down_projection_has_the_transposed_geometry(self):
        path = self.tmp / "geom.gguf"
        # Q8_0 needs whole 32-element rows, so use F32 for the transposed down projection (in=ff, out=d).
        write_moe_gguf(path, layers=1, experts=8, ff=4, d=64, dtype="F32")
        with GgufTensorSource(path) as src:
            sl = S.slice_layer(src, 0)
            try:
                self.assertEqual(sl["gate"][0].shape, (4, 64))   # out=ff, in=d
                self.assertEqual(sl["up"][0].shape, (4, 64))
                self.assertEqual(sl["down"][0].shape, (64, 4))   # out=d, in=ff
                self.assertEqual(sl["gate"].expert_nbytes, 4 * 64 * 4)
                self.assertEqual(sl["down"].expert_nbytes, 64 * 4 * 4)
            finally:
                for one in sl.values():
                    one.release()
        # down has in=ff=3, not a whole Q8_0 block: the fixture builder refuses instead of silently padding.
        with self.assertRaises(ValueError):
            write_moe_gguf(self.tmp / "bad.gguf", layers=1, experts=2, ff=3, d=64, dtype="Q8_0")


class ZeroCopyTests(_Tmp):
    def test_slicing_a_64mib_mmap_allocates_almost_nothing(self):
        size = 64 * 1024 * 1024
        path = self.tmp / "big.bin"
        with open(path, "wb") as fh:
            fh.seek(size - 1)
            fh.write(b"\0")
        with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            mv = memoryview(mm)
            sl = S.ExpertSlicer(mv, n_experts=256, out_features=64, in_features=1024, ggml_type="F32")
            self.assertEqual(sl.total_nbytes, size)
            tracemalloc.start()
            views = [sl.view(e) for e in range(256)] + [x.view for x in sl]
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            self.assertLess(peak, size // 100, f"slicing allocated {peak} bytes - that is a copy")
            self.assertEqual(sum(len(v) for v in views[:256]), size)
            for v in views:
                v.release()
            del sl
            mv.release()

    def test_views_alias_the_buffer_and_see_later_changes(self):
        buf = bytearray(4 * 2 * 4 * 3)  # 3 experts x 2 rows x 4 floats
        sl = S.ExpertSlicer(buf, n_experts=3, out_features=2, in_features=4, ggml_type="F32")
        view = sl.view(1)
        buf[sl.byte_range(1)[0]] = 0xAB
        self.assertEqual(view[0], 0xAB)
        self.assertEqual(sl.view(0)[0], 0)
        self.assertIs(view.obj, buf)

    def test_release_lets_a_pinned_source_close_and_is_idempotent(self):
        path = self.tmp / "rel.bin"
        path.write_bytes(bytes(2 * 4 * 4 * 2))
        with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            mv = memoryview(mm)
            sl = S.ExpertSlicer(mv, n_experts=2, out_features=4, in_features=2, ggml_type="F32")
            self.assertFalse(sl.released)
            with self.assertRaises(BufferError):
                mm.close()  # still pinned by the slicer's view
            sl.release()
            sl.release()  # idempotent
            self.assertTrue(sl.released)
            mv.release()
        self.assertTrue(mm.closed)
        with self.assertRaises(ValueError):
            sl.view(0)  # a released slicer refuses to hand out views

    def test_context_manager_releases_on_exit(self):
        with S.ExpertSlicer(bytearray(32), n_experts=1, out_features=2, in_features=4, ggml_type="F32") as sl:
            self.assertIs(sl.released, False)
            self.assertEqual(len(sl.view(0)), 32)
        self.assertTrue(sl.released)

    def test_read_only_source_views_cannot_be_written(self):
        sl = S.ExpertSlicer(bytes(2 * 4 * 4 * 2), n_experts=2, out_features=4, in_features=2, ggml_type="F32")
        with self.assertRaises(TypeError):
            sl.view(0)[0] = 1


class GeometryAndAccessTests(unittest.TestCase):
    def slicer(self, **kw):
        args = dict(n_experts=4, out_features=3, in_features=64, ggml_type="Q8_0")
        args.update(kw)
        per = args["out_features"] * get_type(args["ggml_type"]).row_size(args["in_features"])
        total = args["n_experts"] * per
        return S.ExpertSlicer((bytes(range(251)) * (total // 251 + 1))[:total], **args)

    def test_derived_sizes(self):
        sl = self.slicer()
        self.assertEqual((sl.row_nbytes, sl.expert_nbytes, sl.total_nbytes), (68, 204, 816))
        self.assertEqual(len(sl), 4)
        self.assertEqual(sl.describe()["ggml_type"], "Q8_0")

    def test_slice_dataclass_fields(self):
        sl = self.slicer(base_offset=1000)
        x = sl[2]
        self.assertEqual((x.expert, x.shape, x.start, x.nbytes, x.end, x.file_offset), (2, (3, 64), 408, 204, 612, 1408))
        self.assertEqual(x.ggml_type.name, "Q8_0")
        self.assertEqual(len(x.view), 204)

    def test_file_offset_requires_a_base(self):
        self.assertIsNone(self.slicer().file_offset(1))
        self.assertEqual(self.slicer(base_offset=0).file_offset(1), 204)

    def test_iteration_yields_every_expert_in_order(self):
        self.assertEqual([x.expert for x in self.slicer()], [0, 1, 2, 3])

    def test_slices_tile_the_tensor_exactly(self):
        sl = self.slicer()
        ranges = [sl.byte_range(i) for i in range(4)]
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], sl.total_nbytes)
        for (_, a_end), (b_start, _) in zip(ranges, ranges[1:]):
            self.assertEqual(a_end, b_start)

    def test_rows(self):
        sl = self.slicer()
        whole = bytes(sl.view(1))
        for r in range(3):
            self.assertEqual(bytes(sl.row(1, r)), whole[r * 68:(r + 1) * 68])
        for bad in (-1, 3, True, 1.0, "0"):
            with self.assertRaises(IndexError):
                sl.row(1, bad)

    def test_gather_preserves_order_and_duplicates(self):
        sl = self.slicer()
        got = sl.gather([3, 0, 3])
        self.assertEqual([bytes(v) for v in got], [bytes(sl.view(3)), bytes(sl.view(0)), bytes(sl.view(3))])
        self.assertEqual(sl.gather([]), [])
        with self.assertRaises(IndexError):
            sl.gather([0, 4])

    def test_expert_ids_are_strict(self):
        sl = self.slicer()
        for bad in (-1, 4, 10 ** 9):
            with self.assertRaises(IndexError):
                sl.view(bad)
        for bad in (True, 1.0, "1", None):
            with self.assertRaises(TypeError):
                sl.view(bad)
        self.assertEqual(len(sl.view(3)), 204)
        self.assertEqual(len(sl.view(0)), 204)

    def test_expert_slice_records_are_immutable(self):
        import dataclasses
        x = self.slicer()[1]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            x.start = 0
        with self.assertRaises(dataclasses.FrozenInstanceError):
            x.expert = 3
        self.assertEqual((x.expert, x.start), (1, 204))

    def test_multi_dimensional_byte_arrays_are_flattened_without_copying(self):
        arr = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)  # 2 experts x 3 rows x 4 bytes (I8 x4)
        sl = S.ExpertSlicer(arr, n_experts=2, out_features=3, in_features=4, ggml_type="I8")
        self.assertEqual(bytes(sl.view(1)), bytes(range(12, 24)))
        probe = np.frombuffer(sl.view(0), dtype=np.uint8)
        self.assertEqual(probe.ctypes.data, arr.ctypes.data)  # same memory, not a copy
        flat = np.arange(24, dtype=np.uint8)
        self.assertEqual(bytes(S.ExpertSlicer(flat, n_experts=2, out_features=3, in_features=4,
                                              ggml_type="I8").view(0)), bytes(range(12)))

    def test_non_byte_buffers_are_cast(self):
        arr = np.arange(2 * 3 * 4, dtype=np.float32)  # 2 experts, 3 rows, 4 floats
        sl = S.ExpertSlicer(arr, n_experts=2, out_features=3, in_features=4, ggml_type="F32")
        self.assertEqual(bytes(sl.view(1)), arr[12:].tobytes())

    def test_quant_types_use_block_geometry(self):
        for name, in_f, row in (("F16", 5, 10), ("Q4_0", 32, 18), ("Q4_K", 256, 144), ("Q6_K", 512, 420)):
            sl = S.ExpertSlicer(bytes(2 * row), n_experts=2, out_features=1, in_features=in_f, ggml_type=name)
            self.assertEqual(sl.expert_nbytes, row, name)

    def test_accepts_ggml_type_ids_and_objects(self):
        for t in (8, "Q8_0", get_type("Q8_0")):
            self.assertEqual(S.ExpertSlicer(bytes(68), n_experts=1, out_features=1, in_features=64,
                                            ggml_type=t).ggml_type.name, "Q8_0")


class ValidationTests(unittest.TestCase):
    def build(self, **kw):
        args = dict(buffer=bytes(64), n_experts=2, out_features=2, in_features=4, ggml_type="F32")
        args.update(kw)
        return S.ExpertSlicer(args.pop("buffer"), **args)

    def test_baseline_is_valid(self):
        self.assertEqual(self.build().expert_nbytes, 32)

    def test_bad_dimensions(self):
        for field in ("n_experts", "out_features", "in_features"):
            for bad in (0, -1, True, 2.0, "2", None):
                with self.assertRaises(S.ExpertSliceError) as ctx:
                    self.build(**{field: bad})
                self.assertEqual(ctx.exception.field, field)

    def test_buffer_must_match_exactly(self):
        for size in (63, 65, 0, 128):
            with self.assertRaises(S.ExpertSliceError) as ctx:
                self.build(buffer=bytes(size))
            self.assertEqual(ctx.exception.field, "buffer")
            self.assertIn("64 bytes", str(ctx.exception))

    def test_row_must_be_whole_blocks(self):
        with self.assertRaises(S.ExpertSliceError) as ctx:
            self.build(buffer=bytes(0), in_features=48, ggml_type="Q8_0")
        self.assertEqual(ctx.exception.field, "ggml_type")
        self.assertIn("multiple of block_size", str(ctx.exception))

    def test_unknown_dtypes(self):
        for bad in ("nope", 999, 4, 31):
            with self.assertRaises(S.ExpertSliceError) as ctx:
                self.build(ggml_type=bad)
            self.assertEqual(ctx.exception.field, "ggml_type")

    def test_bad_base_offset(self):
        for bad in (-1, True, 1.5, "0"):
            with self.assertRaises(S.ExpertSliceError) as ctx:
                self.build(base_offset=bad)
            self.assertEqual(ctx.exception.field, "base_offset")

    def test_error_metadata(self):
        err = S.ExpertSliceError("x", field="f")
        self.assertEqual((err.code, err.subsystem, err.field), ("INVALID_EXPERT_TENSOR", "MOE", "f"))
        self.assertIsInstance(err, ValueError)


class SourceIntegrationTests(_Tmp):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.path = cls.tmp / "src.gguf"
        write_moe_gguf(cls.path, layers=3, experts=8, ff=32, d=64, dtype="Q8_0")

    def test_layers_and_names(self):
        with GgufTensorSource(self.path) as src:
            self.assertEqual(S.layers_with_experts(src), [0, 1, 2])
        self.assertEqual(S.expert_tensor_names(7), {"gate": "blk.7.ffn_gate_exps.weight",
                                                    "up": "blk.7.ffn_up_exps.weight",
                                                    "down": "blk.7.ffn_down_exps.weight"})
        for bad in (-1, True, 1.0, "1"):
            with self.assertRaises(ValueError):
                S.expert_tensor_names(bad)

    def test_incomplete_layer_is_not_listed(self):
        # a layer with only gate/up (no down) must not be reported as an expert layer
        class Fake:
            def list_tensors(self):
                from types import SimpleNamespace as N
                return [N(name="blk.0.ffn_gate_exps.weight"), N(name="blk.0.ffn_up_exps.weight"),
                        N(name="blk.1.ffn_gate_exps.weight"), N(name="blk.1.ffn_up_exps.weight"),
                        N(name="blk.1.ffn_down_exps.weight"), N(name="blk.x.ffn_gate_exps.weight")]
        self.assertEqual(S.layers_with_experts(Fake()), [1])

    def test_orientation_modes(self):
        with GgufTensorSource(self.path) as src:
            name = "blk.0.ffn_gate_exps.weight"  # on-disk ne = (64, 32, 8)
            with S.from_source(src, name) as g:
                self.assertEqual((g.n_experts, g.out_features, g.in_features), (8, 32, 64))
                self.assertEqual(g.base_offset, src.tensor_byte_range(name)[0])
            with S.from_source(src, name, n_experts=8, shape_order="auto") as auto:
                self.assertEqual(auto.n_experts, 8)
            with self.assertRaises(S.ExpertSliceError):  # read as torch order: 64 "experts" of 32 rows x 8 Q8_0 elements -> bad block
                S.from_source(src, name, shape_order="torch")
            with self.assertRaises(ValueError):
                S.from_source(src, name, shape_order="sideways")

    def test_auto_order_follows_the_expert_axis(self):
        from types import SimpleNamespace as N

        class Fake:
            def __init__(self, shape, nbytes):
                self.info = N(name="t", shape=shape, dtype="F32")
                self.buf = bytes(nbytes)

            def list_tensors(self):
                return [self.info]

            def read_tensor_view(self, name):
                return memoryview(self.buf)

        torch_like = Fake((5, 3, 2), 5 * 3 * 2 * 4)   # (E, out, in)
        sl = S.from_source(torch_like, "t", n_experts=5, shape_order="auto")
        self.assertEqual((sl.n_experts, sl.out_features, sl.in_features), (5, 3, 2))
        self.assertIsNone(sl.base_offset)  # source without tensor_byte_range
        ggml_like = Fake((2, 3, 5), 5 * 3 * 2 * 4)    # (in, out, E)
        sl2 = S.from_source(ggml_like, "t", n_experts=5, shape_order="auto")
        self.assertEqual((sl2.n_experts, sl2.out_features, sl2.in_features), (5, 3, 2))
        sl3 = S.from_source(ggml_like, "t", shape_order="auto")  # no hint -> GGUF native
        self.assertEqual(sl3.n_experts, 5)
        sq = Fake((4, 3, 4), 4 * 3 * 4 * 4)           # ambiguous: both axes == 4 -> ggml wins
        self.assertEqual(S.from_source(sq, "t", n_experts=4, shape_order="auto").out_features, 3)

    def test_source_errors(self):
        with GgufTensorSource(self.path) as src:
            with self.assertRaises(S.ExpertSliceError) as ctx:
                S.from_source(src, "blk.0.nope.weight")
            self.assertEqual(ctx.exception.field, "name")
            with self.assertRaises(S.ExpertSliceError) as ctx:
                S.from_source(src, "token_embd.weight")
            self.assertEqual(ctx.exception.field, "shape")
            with self.assertRaises(S.ExpertSliceError) as ctx:
                S.from_source(src, "blk.0.ffn_gate_exps.weight", n_experts=16)
            self.assertEqual(ctx.exception.field, "n_experts")

    def test_cli(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(S.main([str(self.path)]), 0)
        text = out.getvalue()
        self.assertIn(S.PASS_TOKEN, text)
        self.assertEqual(text.count("experts=8"), 9)  # 3 layers x 3 projections
        self.assertIn("type=Q8_0", text)
        kq = self.tmp / "kquant.gguf"
        write_moe_gguf(kq, layers=1, experts=4, ff=256, d=256, dtype="Q4_K")
        with contextlib.redirect_stdout(io.StringIO()) as kout:
            self.assertEqual(S.main([str(kq)]), 0)  # needs packed_quants=True to even open K-quants
        self.assertIn("type=Q4_K", kout.getvalue())
        self.assertIn(f"expert_bytes={256 * 144}", kout.getvalue())
        dense = self.tmp / "dense.gguf"
        write_moe_gguf(dense, layers=0, experts=1, ff=2, d=64, dtype="Q8_0")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(S.main([str(dense)]), 1)
            self.assertEqual(S.main([]), 2)


if __name__ == "__main__":
    result = unittest.main(verbosity=1, exit=False).result
    if result.wasSuccessful() and result.testsRun >= 30:
        print("ATLAS_363_EXPERT_SLICE PASS")
        sys.exit(0)
    sys.exit(1)
