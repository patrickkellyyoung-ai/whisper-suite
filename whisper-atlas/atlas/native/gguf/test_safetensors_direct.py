"""Tests for atlas/native/gguf/safetensors_direct.py (ATLAS3-037-R2).

Writes genuine .safetensors files, then checks header validation, dtype
conversion, Q8_0 quantisation error bounds, agreement with the reference gguf-py
Q8_0 codec, and (when CUDA is present) the device upload.

Run:  python -I atlas\\native\\gguf\\test_safetensors_direct.py   (prints ATLAS3-037-R2 PASS)
"""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import safetensors_direct as sd  # noqa: E402

REF_GGUF_PY = Path(r"C:\Users\Kelly\Desktop\Projects\WhisperAgentPure\app\src\main\cpp\llama.cpp\gguf-py")


def write_file(path, entries, header_extra=None):
    """entries: name -> (dtype_str, shape, raw_bytes). Writes a valid safetensors file."""
    header = {}
    blobs = []
    offset = 0
    for name, (dtype, shape, raw) in entries.items():
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    if header_extra:
        header.update(header_extra)
    hjson = json.dumps(header).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hjson)))
        fh.write(hjson)
        for b in blobs:
            fh.write(b)
    return str(path)


def f32_entry(arr):
    arr = np.ascontiguousarray(arr, dtype="<f4")
    return ("F32", arr.shape, arr.tobytes())


def bf16_bytes(arr):
    bits = np.ascontiguousarray(arr, dtype="<f4").view("<u4") >> 16
    return bits.astype("<u2").tobytes()


class TmpCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class HeaderTests(TmpCase):
    def test_reads_names_shapes_dtypes_and_absolute_offsets(self):
        p = write_file(self.dir / "a.safetensors", {
            "w": f32_entry(np.zeros((2, 3))),
            "b": f32_entry(np.ones(4)),
        })
        tensors = sd.read_header(p)
        self.assertEqual(tensors["w"].shape, (2, 3))
        self.assertEqual(tensors["w"].dtype, "F32")
        self.assertEqual(tensors["w"].end - tensors["w"].begin, 24)
        self.assertEqual(tensors["b"].begin, tensors["w"].end)

    def test_metadata_block_is_ignored(self):
        p = write_file(self.dir / "m.safetensors", {"w": f32_entry(np.zeros(2))},
                       header_extra={"__metadata__": {"format": "pt"}})
        self.assertEqual(set(sd.read_header(p)), {"w"})

    def test_too_short_file_rejected(self):
        p = self.dir / "short.safetensors"
        p.write_bytes(b"\x01\x00")
        with self.assertRaises(sd.SafetensorsError):
            sd.read_header(str(p))

    def test_absurd_header_length_rejected(self):
        p = self.dir / "huge.safetensors"
        p.write_bytes(struct.pack("<Q", 1 << 40) + b"{}")
        with self.assertRaises(sd.SafetensorsError):
            sd.read_header(str(p))

    def test_invalid_json_rejected(self):
        p = self.dir / "badjson.safetensors"
        body = b"{not json"
        p.write_bytes(struct.pack("<Q", len(body)) + body)
        with self.assertRaises(sd.SafetensorsError):
            sd.read_header(str(p))

    def test_offsets_past_end_of_file_rejected(self):
        p = self.dir / "oob.safetensors"
        hjson = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode()
        p.write_bytes(struct.pack("<Q", len(hjson)) + hjson + b"\x00" * 8)  # only 8 data bytes
        with self.assertRaises(sd.SafetensorsError):
            sd.read_header(str(p))

    def test_size_must_match_shape_and_dtype(self):
        p = self.dir / "mismatch.safetensors"
        hjson = json.dumps({"w": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}}).encode()
        p.write_bytes(struct.pack("<Q", len(hjson)) + hjson + b"\x00" * 8)
        with self.assertRaises(sd.SafetensorsError):
            sd.read_header(str(p))

    def test_unsupported_dtype_rejected(self):
        p = self.dir / "int.safetensors"
        hjson = json.dumps({"w": {"dtype": "I64", "shape": [1], "data_offsets": [0, 8]}}).encode()
        p.write_bytes(struct.pack("<Q", len(hjson)) + hjson + b"\x00" * 8)
        with self.assertRaises(sd.SafetensorsError):
            sd.read_header(str(p))


class DtypeTests(TmpCase):
    def test_f16_and_bf16_convert_to_f32(self):
        vals = np.array([1.5, -2.25, 0.0, 8.0], dtype=np.float32)
        p = write_file(self.dir / "mix.safetensors", {
            "h": ("F16", (4,), vals.astype("<f2").tobytes()),
            "g": ("BF16", (4,), bf16_bytes(vals)),
        })
        tensors = sd.read_header(p)
        np.testing.assert_array_equal(sd.load_tensor_f32(p, tensors["h"]), vals)
        np.testing.assert_array_equal(sd.load_tensor_f32(p, tensors["g"]), vals)

    def test_f32_load_preserves_shape(self):
        data = np.arange(12, dtype=np.float32).reshape(3, 4)
        p = write_file(self.dir / "f.safetensors", {"w": f32_entry(data)})
        out = sd.load_tensor_f32(p, sd.read_header(p)["w"])
        self.assertEqual(out.shape, (3, 4))
        np.testing.assert_array_equal(out, data)


class Q8Tests(TmpCase):
    def test_round_trip_error_is_within_half_a_step_per_block(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal(256).astype(np.float32) * 3
        packed = sd.quantize_q8_0(x)
        back = sd.dequantize_q8_0(packed, 256)
        blocks = x.reshape(-1, 32)
        # The step is the fp16 scale that is stored in the block, not the fp32 ideal.
        steps = (np.max(np.abs(blocks), axis=1) / 127.0).astype("<f2").astype(np.float32)
        err = np.abs(back.reshape(-1, 32) - blocks)
        self.assertTrue(np.all(err <= steps[:, None] * 0.5 + 1e-6),
                        f"max excess {float(np.max(err - steps[:, None] * 0.5)):.3g}")

    def test_block_layout_is_34_bytes_with_fp16_scale(self):
        x = np.zeros(64, dtype=np.float32)
        x[0] = 12.7  # block 0 scale = 0.1 exactly representable enough
        packed = sd.quantize_q8_0(x)
        self.assertEqual(len(packed), 2 * 34)
        scale = np.frombuffer(packed[0:2], dtype="<f2")[0]
        self.assertAlmostEqual(float(scale), 0.1, places=3)
        self.assertEqual(np.frombuffer(packed[2:34], dtype=np.int8)[0], 127)

    def test_all_zero_block_has_zero_scale_and_codes(self):
        packed = sd.quantize_q8_0(np.zeros(32, dtype=np.float32))
        self.assertEqual(np.frombuffer(packed[0:2], dtype="<f2")[0], 0)
        self.assertFalse(any(packed[2:]))

    def test_extreme_values_clip_to_int8_range(self):
        x = np.array([-5.0, 5.0] + [0.0] * 30, dtype=np.float32)
        codes = np.frombuffer(sd.quantize_q8_0(x)[2:], dtype=np.int8)
        self.assertEqual(int(codes[0]), -127)
        self.assertEqual(int(codes[1]), 127)

    def test_non_multiple_of_32_rejected(self):
        with self.assertRaises(sd.SafetensorsError):
            sd.quantize_q8_0(np.zeros(33, dtype=np.float32))

    def test_non_finite_values_rejected(self):
        x = np.zeros(32, dtype=np.float32)
        x[4] = np.nan
        with self.assertRaises(sd.SafetensorsError):
            sd.quantize_q8_0(x)

    def test_load_q8_0_from_file_end_to_end(self):
        data = np.linspace(-2, 2, 96, dtype=np.float32).reshape(3, 32)
        p = write_file(self.dir / "q.safetensors", {"w": f32_entry(data)})
        packed, shape = sd.load_q8_0(p, "w")
        self.assertEqual(shape, (3, 32))
        back = sd.dequantize_q8_0(packed, 96).reshape(shape)
        self.assertLess(float(np.max(np.abs(back - data))), 2.0 / 127)

    def test_missing_tensor_name_rejected(self):
        p = write_file(self.dir / "n.safetensors", {"w": f32_entry(np.zeros(32))})
        with self.assertRaises(sd.SafetensorsError):
            sd.load_q8_0(p, "nope")


@unittest.skipUnless((REF_GGUF_PY / "gguf" / "quants.py").exists(), "reference gguf-py not present")
class ReferenceCodecTests(unittest.TestCase):
    def test_q8_0_matches_reference_codec(self):
        sys.path.insert(0, str(REF_GGUF_PY))
        try:
            from gguf.quants import quantize, dequantize  # type: ignore
            from gguf.constants import GGMLQuantizationType  # type: ignore
        finally:
            sys.path.pop(0)
        rng = np.random.default_rng(9)
        x = rng.standard_normal((4, 64)).astype(np.float32)
        mine = sd.quantize_q8_0(x)
        ref_blocks = quantize(x, GGMLQuantizationType.Q8_0)
        ref_bytes = np.ascontiguousarray(ref_blocks).reshape(-1).view(np.uint8).tobytes()
        self.assertEqual(len(mine), len(ref_bytes))
        mine_codes = np.frombuffer(mine, dtype=np.uint8).reshape(-1, 34)[:, 2:].view(np.int8).astype(int)
        ref_codes = np.frombuffer(ref_bytes, dtype=np.uint8).reshape(-1, 34)[:, 2:].view(np.int8).astype(int)
        # Round-half-even vs round-half-away can differ by one code on exact ties only.
        self.assertLessEqual(int(np.max(np.abs(mine_codes - ref_codes))), 1)
        ref_back = dequantize(np.frombuffer(ref_bytes, dtype=np.uint8).reshape(-1, 34),
                              GGMLQuantizationType.Q8_0).reshape(-1)
        mine_back = sd.dequantize_q8_0(mine, x.size)
        # Each element may differ from the reference by at most one quantisation step of its block.
        scales = np.frombuffer(mine, dtype=np.uint8).reshape(-1, 34)[:, 0:2].copy().view("<f2").astype(np.float32)
        steps = np.repeat(scales.reshape(-1), 32)
        self.assertTrue(np.all(np.abs(mine_back - ref_back) <= steps + 1e-6))
        # Tie-breaking differences should be rare; anything else would be a real codec mismatch.
        self.assertLess(float(np.mean(mine_codes != ref_codes)), 0.01)


class DeviceUploadTests(TmpCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch  # type: ignore
            cls.has_cuda = torch.cuda.is_available()
        except ImportError:
            cls.has_cuda = False

    def test_upload_round_trips_bytes_to_cuda(self):
        if not self.has_cuda:
            self.skipTest("no CUDA device")
        packed = sd.quantize_q8_0(np.linspace(-1, 1, 128, dtype=np.float32))
        dev = sd.upload_q8_0(packed)
        self.assertEqual(dev.device.type, "cuda")
        self.assertEqual(dev.cpu().numpy().tobytes(), packed)

    def test_upload_without_cuda_is_a_clear_error(self):
        if self.has_cuda:
            self.skipTest("CUDA is present, so the no-device path cannot be reached")
        with self.assertRaises(sd.SafetensorsError):
            sd.upload_q8_0(bytes(34))


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("ATLAS3-037-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
