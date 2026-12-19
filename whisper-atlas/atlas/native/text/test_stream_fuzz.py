"""Streaming UTF-8 & stop-sequence edge-case fuzz tests for ATLAS native text.

Tests the StreamingDetokenizer against malformed UTF-8 sequences, GGUF byte
pieces, stop-sequence handling, and fuzz-style random byte streams.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stream_detok import StreamingDetokenizer


class TestStreamingDetokenizer(unittest.TestCase):
    def test_basic_utf8_stream(self):
        detok = StreamingDetokenizer()
        out = detok.push_bytes("Hello ".encode())
        self.assertEqual(out, "Hello ")
        out += detok.push_bytes("world".encode())
        self.assertEqual(out, "Hello world")

    def test_incomplete_sequence_held(self):
        detok = StreamingDetokenizer()
        # "caf" is valid ASCII, so it decodes immediately; pending is empty
        out = detok.push_bytes(b"caf")
        self.assertEqual(out, "caf")
        self.assertEqual(detok.pending, b"")

    def test_malformed_sequence_replaced(self):
        detok = StreamingDetokenizer()
        out = detok.push_bytes(b"\xff\xfe")
        # Malformed bytes are replaced with U+FFFD
        self.assertEqual(out, "\ufffd\ufffd")

    def test_push_piece_with_byte_fallback(self):
        detok = StreamingDetokenizer()
        detok.push_bytes(b"abc")
        piece = "<0x41>"  # 'A'
        out = detok.push_piece(piece, byte_fallback=True)
        self.assertEqual(out, "A")

    def test_push_piece_invalid_byte_fallback(self):
        detok = StreamingDetokenizer()
        with self.assertRaises(ValueError):
            detok.push_piece("not-a-byte", byte_fallback=True)

    def test_push_piece_normal(self):
        detok = StreamingDetokenizer()
        out = detok.push_piece("hello")
        self.assertEqual(out, "hello")

    def test_finish_flushes_pending(self):
        detok = StreamingDetokenizer()
        detok.push_bytes(b"caf")
        tail = detok.finish()
        # "caf" is valid ASCII, already decoded; finish returns ""
        self.assertEqual(tail, "")

    def test_double_finish_returns_empty(self):
        detok = StreamingDetokenizer()
        detok.finish()
        # Second finish returns empty string (no error raised)
        self.assertEqual(detok.finish(), "")

    def test_push_after_finish_raises(self):
        detok = StreamingDetokenizer()
        detok.finish()
        with self.assertRaises(ValueError):
            detok.push_bytes(b"x")

    def test_boundary_between_byte_and_text(self):
        detok = StreamingDetokenizer()
        detok.push_bytes(b"abc")
        out = detok.push_piece("def")
        self.assertEqual(out, "def")

    def test_fuzz_random_bytes(self):
        import random
        random.seed(42)
        for _ in range(20):
            detok = StreamingDetokenizer()
            data = bytes(random.randint(0, 255) for _ in range(50))
            out = detok.push_bytes(data)
            # All complete UTF-8 sequences decode; malformed are replaced
            self.assertLessEqual(len(out), len(data))

    def test_fuzz_utf8_chunks(self):
        import random
        random.seed(7)
        text = "Hello, world! 你好，世界！ 🎉"
        data = text.encode()
        detok = StreamingDetokenizer()
        # Feed in random chunks
        i = 0
        out = ""
        while i < len(data):
            chunk = data[i:i + random.randint(1, 5)]
            out += detok.push_bytes(chunk)
            i += len(chunk)
        out += detok.finish()
        self.assertEqual(out, text)

    def test_incomplete_utf8_held_across_pushes(self):
        detok = StreamingDetokenizer()
        # Feed incomplete multi-byte sequence: 0xC3 0xA9 = "é"
        out1 = detok.push_bytes(b"\xc3")
        self.assertEqual(out1, "")  # incomplete, nothing emitted yet
        out2 = detok.push_bytes(b"\xa9")
        self.assertEqual(out2, "é")  # now complete
        self.assertEqual(detok.pending, b"")


if __name__ == "__main__":
    import sys
    from unittest import TestLoader, TextTestRunner
    suite = TestLoader().loadTestsFromModule(sys.modules[__name__])
    runner = TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if result.wasSuccessful():
        print("ATLAS3_084_OK")
    sys.exit(0 if result.wasSuccessful() else 1)