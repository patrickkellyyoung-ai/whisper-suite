"""Tests for apex/atlas_v3/gguf_inspector.py (APEX2-072-R2).

Writes genuine GGUF files (header, typed metadata, tensor table) into a temp
directory and inspects them. Run:  python -I apex\\atlas_v3\\test_gguf_inspector.py
(prints APEX2-072-R2 PASS)
"""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.atlas_v3 import gguf_inspector as gi  # noqa: E402

GGUF_PARENT = Path(r"C:\Users\Kelly\Desktop\Projects\WhisperAgentPure\app\src\main\cpp\llama.cpp\gguf-py")


def _str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _kv_u32(key, v):
    return _str(key) + struct.pack("<I", 4) + struct.pack("<I", v)


def _kv_u64(key, v):
    return _str(key) + struct.pack("<I", 10) + struct.pack("<Q", v)


def _kv_str(key, v):
    return _str(key) + struct.pack("<I", 8) + _str(v)


def _kv_str_array(key, items):
    body = struct.pack("<I", 8) + struct.pack("<Q", len(items)) + b"".join(_str(i) for i in items)
    return _str(key) + struct.pack("<I", 9) + body


def _tensor(name, dims, type_id):
    out = _str(name) + struct.pack("<I", len(dims))
    out += b"".join(struct.pack("<Q", d) for d in dims)
    out += struct.pack("<I", type_id) + struct.pack("<Q", 0)
    return out


def write_gguf(path: Path, kvs, tensors, version=3) -> Path:
    blob = b"GGUF" + struct.pack("<I", version)
    blob += struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kvs))
    blob += b"".join(kvs) + b"".join(tensors)
    path.write_bytes(blob)
    return path


def llama_kvs(ctx=4096, layers=2, emb=256, heads=8, kv_heads=2):
    return [
        _kv_str("general.architecture", "llama"),
        _kv_u64("llama.context_length", ctx),
        _kv_u32("llama.block_count", layers),
        _kv_u32("llama.embedding_length", emb),
        _kv_u32("llama.attention.head_count", heads),
        _kv_u32("llama.attention.head_count_kv", kv_heads),
    ]


class GGUFCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def make(self, name, kvs, tensors, version=3):
        return str(write_gguf(self.dir / name, kvs, tensors, version))


class MetadataTests(GGUFCase):
    def test_architecture_context_and_shape_fields(self):
        path = self.make("m.gguf", llama_kvs(ctx=8192), [_tensor("w", [256, 256], 1)])
        info = gi.inspect_gguf(path)
        self.assertEqual(info.version, 3)
        self.assertEqual(info.arch, "llama")
        self.assertEqual(info.context_length, 8192)
        self.assertEqual(info.block_count, 2)
        self.assertEqual(info.embedding_length, 256)
        self.assertEqual(info.head_count, 8)
        self.assertEqual(info.head_count_kv, 2)

    def test_missing_kv_head_count_falls_back_to_head_count(self):
        kvs = [_kv_str("general.architecture", "llama"), _kv_u32("llama.attention.head_count", 4)]
        info = gi.inspect_gguf(self.make("nokv.gguf", kvs, [_tensor("w", [32, 32], 0)]))
        self.assertEqual(info.head_count_kv, 4)
        self.assertIsNone(info.context_length)
        self.assertIsNone(info.vram_estimate_bytes)  # cannot estimate KV without ctx

    def test_string_array_metadata_is_skipped_safely(self):
        kvs = llama_kvs() + [_kv_str_array("tokenizer.ggml.tokens", ["<s>", "a", "b"])]
        info = gi.inspect_gguf(self.make("arr.gguf", kvs, [_tensor("w", [32, 32], 1)]))
        self.assertEqual(info.arch, "llama")

    def test_version_two_is_accepted(self):
        info = gi.inspect_gguf(self.make("v2.gguf", llama_kvs(), [_tensor("w", [32, 32], 1)], version=2))
        self.assertEqual(info.version, 2)


class QuantAndSizeTests(GGUFCase):
    def test_histogram_and_dominant_quant_by_elements(self):
        tensors = [
            _tensor("big", [256, 256], 12),   # Q4_K, 65536 elems
            _tensor("small", [32, 32], 1),    # F16, 1024 elems
        ]
        info = gi.inspect_gguf(self.make("mix.gguf", llama_kvs(), tensors))
        self.assertEqual(info.quant_histogram, {"F16": 1024, "Q4_K": 65536})
        self.assertEqual(info.dominant_quant, "Q4_K")

    def test_weight_bytes_follow_block_layout(self):
        tensors = [
            _tensor("f16", [32, 32], 1),       # 1024 * 2 = 2048
            _tensor("q4k", [256, 2], 12),      # 512 elems = 2 blocks * 144 = 288
            _tensor("q8", [32, 4], 8),         # 128 elems = 4 blocks * 34 = 136
        ]
        info = gi.inspect_gguf(self.make("bytes.gguf", llama_kvs(), tensors))
        self.assertEqual(info.weight_bytes, 2048 + 288 + 136)

    def test_kv_cache_and_vram_estimate_formula(self):
        # 2 * layers(2) * ctx(4096) * kv_heads(2) * head_dim(256/8=32) * 2 bytes
        expected_kv = 2 * 2 * 4096 * 2 * 32 * 2
        tensors = [_tensor("w", [256, 256], 1)]  # F16: 131072 bytes
        info = gi.inspect_gguf(self.make("kv.gguf", llama_kvs(ctx=4096), tensors))
        self.assertEqual(info.kv_cache_bytes_at_ctx, expected_kv)
        self.assertEqual(info.vram_estimate_bytes, 131072 + expected_kv)

    def test_all_block_sizes_match_gguf_reference_table(self):
        # Spot-check the table against the values the reference gguf-py uses.
        self.assertEqual(gi.GGML_TYPES[12][1:], (256, 144))   # Q4_K
        self.assertEqual(gi.GGML_TYPES[8][1:], (32, 34))      # Q8_0
        self.assertEqual(gi.GGML_TYPES[23][1:], (256, 136))   # IQ4_XS
        self.assertEqual(gi.GGML_TYPES[30][1:], (1, 2))       # BF16


class RejectionTests(GGUFCase):
    def test_bad_magic(self):
        p = self.dir / "bad.gguf"
        p.write_bytes(b"NOPE" + b"\x00" * 64)
        with self.assertRaises(gi.GGUFError):
            gi.inspect_gguf(str(p))

    def test_unsupported_version(self):
        with self.assertRaises(gi.GGUFError):
            gi.inspect_gguf(self.make("v9.gguf", llama_kvs(), [_tensor("w", [32, 32], 1)], version=9))

    def test_truncated_file(self):
        full = Path(self.make("trunc_src.gguf", llama_kvs(), [_tensor("w", [32, 32], 1)]))
        cut = self.dir / "trunc.gguf"
        cut.write_bytes(full.read_bytes()[:30])
        with self.assertRaises(gi.GGUFError):
            gi.inspect_gguf(str(cut))

    def test_unknown_tensor_type(self):
        with self.assertRaises(gi.GGUFError):
            gi.inspect_gguf(self.make("ty.gguf", llama_kvs(), [_tensor("w", [32, 32], 99)]))

    def test_element_count_not_multiple_of_block(self):
        with self.assertRaises(gi.GGUFError):
            gi.inspect_gguf(self.make("blk.gguf", llama_kvs(), [_tensor("w", [100, 1], 12)]))

    def test_missing_file(self):
        with self.assertRaises(gi.GGUFError):
            gi.inspect_gguf(str(self.dir / "absent.gguf"))

    def test_zero_rank_tensor(self):
        bad = _str("w") + struct.pack("<I", 0) + struct.pack("<I", 0) + struct.pack("<Q", 0)
        blob = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 1) + struct.pack("<Q", 0) + bad
        p = self.dir / "rank0.gguf"
        p.write_bytes(blob)
        with self.assertRaises(gi.GGUFError):
            gi.inspect_gguf(str(p))


@unittest.skipUnless((GGUF_PARENT / "gguf" / "constants.py").exists(), "reference gguf-py not present")
class ReferenceCrossCheckTests(unittest.TestCase):
    def test_block_table_matches_reference_gguf_py(self):
        sys.path.insert(0, str(GGUF_PARENT))
        try:
            from gguf.constants import GGML_QUANT_SIZES  # type: ignore
        finally:
            sys.path.pop(0)
        for type_id, (name, block_elems, block_bytes) in gi.GGML_TYPES.items():
            ref = GGML_QUANT_SIZES[type_id]
            self.assertEqual((block_elems, block_bytes), tuple(ref), f"{name} (id {type_id})")


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-072-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
