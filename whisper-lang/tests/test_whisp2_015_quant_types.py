"""Verify real packed bytes, shared storage, and the Whisper stdlib binding."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from whisper_lang.v2_ai.quant_types import q4_k, q8_0
from whisper_lang.vm.full_runtime import run_whisper_program


class QuantBufferTests(unittest.TestCase):
    def test_q4_k_scale_minimum_high_bits_and_nibble_order(self):
        scales = [1, 2, 3, 4, 17, 34, 51, 63]
        mins = [5, 6, 7, 8, 63, 51, 34, 17]
        meta = bytearray(12)
        for i in range(4):
            meta[i] = scales[i] + ((scales[i + 4] // 16) * 64)
            meta[i + 4] = mins[i] + ((mins[i + 4] // 16) * 64)
            meta[i + 8] = (scales[i + 4] % 16) + ((mins[i + 4] % 16) * 16)
        quant = bytes(((position + pair) % 16) + 16 * ((15 - position + pair) % 16)
                      for pair in range(4) for position in range(32))
        with q4_k(struct.pack("<ee", 0.5, 0.25) + meta + quant) as view:
            self.assertEqual(len(view), 256)
            for index in range(256):
                group, pos = divmod(index, 32)
                expected_nibble = ((15 - pos if group % 2 else pos) + group // 2) % 16
                self.assertEqual(view.value_at(index), 0.5 * scales[group] * expected_nibble - 0.25 * mins[group])

    def test_q8_0_subviews_borrow_the_exporter_and_decode_signed_bytes(self):
        block = struct.pack("<e32b", 0.5, *range(-16, 16))
        source = bytearray(block + block)
        with q8_0(source) as whole, whole.slice_blocks(1, 1) as second, second.packed() as packed:
            self.assertIs(packed.obj, source)
            self.assertTrue(packed.readonly)
            self.assertEqual([second.value_at(i) for i in (0, 15, 16, 31)], [-8, -0.5, 0, 7.5])
            source[36] = 128
            self.assertEqual(second.value_at(0), -64)
            with self.assertRaises(IndexError):
                whole.slice_blocks(2, 1)
            with self.assertRaises(IndexError):
                second.value_at(32)
        source.extend(b"\0")

    def test_truncated_and_strided_buffers_are_refused(self):
        with self.assertRaisesRegex(ValueError, "complete"):
            q4_k(bytes(143))
        with self.assertRaisesRegex(ValueError, "contiguous"):
            q8_0(memoryview(bytes(68))[::2])
        with q8_0(b"") as empty:
            self.assertEqual(len(empty), 0)

    def test_whisper_program_decodes_value_from_mapped_file(self):
        with tempfile.TemporaryDirectory() as scratch:
            file = Path(scratch) / "q8.bin"
            file.write_bytes(struct.pack("<e32b", 0.5, *range(-16, 16)))
            _, _, env = run_whisper_program(
                "import std.io as io\n"
                "import std.quant as quant\n"
                f"let mapped = io.mmap_slice({json.dumps(file.as_posix())}).unwrap()\n"
                "let bytes_view = mapped.view()\n"
                "let packed_view = quant.q8_0(bytes_view)\n"
                "let result = packed_view.value_at(1)\n"
                "packed_view.close()\n"
                "bytes_view.release()\n"
                "mapped.close()\n",
                call_main=False,
            )
            self.assertEqual(env["result"], -7.5)
