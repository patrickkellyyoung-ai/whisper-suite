"""Tests for the Pillar 1 GGUF-to-GPU integration.

Synthetic GGUF v3 files cover the parser's edge cases (bad magic, version, truncation,
metadata arrays, unsupported tensor types). The real-model tests read a real Qwen GGUF
from disk and push its Q6_K tensor through the GPU kernel.
"""
import os
import shutil
import struct
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pillar1_integration as P  # noqa: E402


def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def build_gguf(path, *, tensors, kv=b"", version=3, kv_count=0, alignment_kv=True):
    """Write a GGUF file. tensors: list of (name, dims, ggml_type, data_bytes)."""
    header = b"GGUF" + struct.pack("<I", version) + struct.pack("<Q", len(tensors))
    header += struct.pack("<Q", kv_count)
    header += kv
    infos = b""
    data = b""
    for name, dims, ttype, blob in tensors:
        infos += _s(name) + struct.pack("<I", len(dims))
        infos += b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<I", ttype) + struct.pack("<Q", len(data))
        data += blob
        data += b"\x00" * ((-len(data)) % 32)
    blob_all = header + infos
    pad = (-len(blob_all)) % 32
    with open(path, "wb") as fh:
        fh.write(blob_all + b"\x00" * pad + data)


class SyntheticParseTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="p1_test_")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def _path(self, name="m.gguf"):
        return os.path.join(self.dir, name)

    def test_bad_magic_rejected(self):
        path = self._path()
        with open(path, "wb") as fh:
            fh.write(b"NOPE" + b"\x00" * 40)
        with self.assertRaises(P.GgufError):
            P.read_header(path)

    def test_wrong_version_rejected(self):
        path = self._path()
        build_gguf(path, tensors=[], version=2)
        with self.assertRaises(P.GgufError):
            P.read_header(path)

    def test_metadata_scalar_and_array_values_parsed(self):
        kv = _s("general.architecture") + struct.pack("<I", 8) + _s("llama")
        kv += _s("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 32)
        kv += _s("tags") + struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", 2)
        kv += _s("a") + _s("bb")
        path = self._path()
        build_gguf(path, tensors=[], kv=kv, kv_count=3)
        meta, tensors = P.read_header(path)
        self.assertEqual(meta["general.architecture"], "llama")
        self.assertEqual(meta["general.alignment"], 32)
        self.assertEqual(tensors, [])

    def test_f16_tensor_size_and_roundtrip(self):
        vals = np.arange(8, dtype="<f2")
        path = self._path()
        build_gguf(path, tensors=[("w", (8,), P.TYPE_F16, vals.tobytes())])
        _, tensors = P.read_header(path)
        self.assertEqual(tensors[0].nbytes, 16)
        got = np.frombuffer(P.read_tensor_bytes(path, tensors[0]), dtype="<f2")
        self.assertTrue(np.array_equal(got, vals))

    def test_unsupported_type_listed_but_refused_on_load(self):
        path = self._path()
        build_gguf(path, tensors=[("q5", (256,), 13, b"\x00" * 176)])
        _, tensors = P.read_header(path)
        self.assertEqual(tensors[0].nbytes, P.UNKNOWN_SIZE)
        with self.assertRaises(P.GgufError):
            P.read_tensor_bytes(path, tensors[0])

    def test_non_block_multiple_rejected(self):
        path = self._path()
        build_gguf(path, tensors=[("q", (100,), P.TYPE_Q6_K, b"\x00" * 210)])
        with self.assertRaises(P.GgufError):
            P.read_header(path)

    def test_truncated_tensor_detected(self):
        path = self._path()
        build_gguf(path, tensors=[("w", (8,), P.TYPE_F16, b"\x00" * 16)])
        _, tensors = P.read_header(path)
        with open(path, "r+b") as fh:
            fh.truncate(tensors[0].offset + 4)
        with self.assertRaises(P.GgufError):
            P.read_tensor_bytes(path, tensors[0])

    def test_find_tensor_picks_smallest_suitable(self):
        small = b"\x00" * 210  # one Q6_K block
        path = self._path()
        build_gguf(path, tensors=[
            ("big", (256, 2), P.TYPE_Q6_K, b"\x00" * 420),
            ("small", (256, 1), P.TYPE_Q6_K, small),
        ])
        _, tensors = P.read_header(path)
        self.assertEqual(P.find_tensor(tensors, P.TYPE_Q6_K, max_bytes=10_000).name, "small")
        self.assertIsNone(P.find_tensor(tensors, P.TYPE_Q6_K, max_bytes=100))
        self.assertIsNone(P.find_tensor(tensors, P.TYPE_Q4_K, max_bytes=10_000))

    def test_alignment_of_data_start(self):
        path = self._path()
        build_gguf(path, tensors=[("w", (16,), P.TYPE_F32, np.zeros(16, "<f4").tobytes())])
        _, tensors = P.read_header(path)
        self.assertEqual(tensors[0].offset % 32, 0)


class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(P.DEFAULT_MODEL):
            raise unittest.SkipTest("reference model not present on this host")
        cls.meta, cls.tensors = P.read_header(P.DEFAULT_MODEL)

    def test_real_header_counts_and_architecture(self):
        self.assertEqual(len(self.tensors), 427)
        self.assertEqual(self.meta.get("general.architecture"), "qwen35")

    def test_real_q6k_size_matches_block_math(self):
        info = P.find_tensor(self.tensors, P.TYPE_Q6_K, max_bytes=8 * 1024 * 1024)
        self.assertIsNotNone(info)
        self.assertEqual(info.nbytes, (info.n_elements // 256) * 210)

    def test_real_tensor_bytes_have_expected_length(self):
        info = P.find_tensor(self.tensors, P.TYPE_Q6_K, max_bytes=8 * 1024 * 1024)
        raw = P.read_tensor_bytes(P.DEFAULT_MODEL, info)
        self.assertEqual(len(raw), info.nbytes)

    def test_gpu_roundtrip_is_byte_identical(self):
        rng = np.random.default_rng(9)
        blob = rng.integers(0, 256, size=3001, dtype=np.uint8).tobytes()
        same, _ = P.gpu_roundtrip(blob)
        self.assertTrue(same)

    def test_full_integration_smoke(self):
        result = P.run_smoke()
        self.assertEqual(result["tensor_sha256"], result["gpu_roundtrip_sha256"])
        self.assertLess(result["max_abs_err"], 1e-3)
        self.assertEqual(result["type"], "Q6_K")


def main() -> int:
    suite = unittest.TestSuite()
    for case in (SyntheticParseTests, RealModelTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("PILLAR1_INTEGRATION_TESTS: PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
