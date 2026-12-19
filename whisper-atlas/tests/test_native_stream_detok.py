"""Verify the native UTF-8 detokenizer over byte and GGUF token boundaries."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.native.text.stream_detok import StreamingDetokenizer
from atlas.tokenizer.gguf_spm import GGUFSPMTokenizer, TYPE_BYTE, TYPE_NORMAL
from atlas.tokenizer.universal import UniversalTokenizer


class NativeStreamDetokTests(unittest.TestCase):
    def test_every_split_matches_complete_utf8_decode(self):
        raw = "go \u00e9\u20ac\U0001f600\n".encode("utf-8")
        for split in range(len(raw) + 1):
            with self.subTest(split=split):
                decoder = StreamingDetokenizer()
                first = decoder.push_bytes(raw[:split])
                self.assertEqual(first, raw[:split].decode("utf-8", errors="ignore"))
                self.assertLessEqual(len(decoder.pending), 3)
                self.assertEqual(first + decoder.push_bytes(raw[split:]) + decoder.finish(), raw.decode())

    def test_malformed_runs_do_not_delay_valid_following_bytes(self):
        raw = b"\xffab\xe2(\xa1xyz\xf0\x9f"
        for split in range(len(raw) + 1):
            with self.subTest(split=split):
                decoder = StreamingDetokenizer()
                actual = decoder.push_bytes(raw[:split]) + decoder.push_bytes(raw[split:]) + decoder.finish()
                self.assertEqual(actual, raw.decode("utf-8", errors="replace"))
                self.assertEqual(decoder.finish(), "")
                with self.assertRaisesRegex(ValueError, "finished"):
                    decoder.push_bytes(b"x")

    def test_literal_boundary_preserves_order_and_literal_byte_spelling(self):
        decoder = StreamingDetokenizer()
        self.assertEqual(decoder.push_piece("<0xF0>", byte_fallback=True), "")
        self.assertEqual(decoder.push_piece(""), "")
        self.assertEqual(decoder.push_piece("<0xGG>"), "\ufffd<0xGG>")
        self.assertEqual(decoder.push_piece("<0x41>"), "<0x41>")
        with self.assertRaises(ValueError):
            decoder.push_piece("<0xGG>", byte_fallback=True)
        self.assertEqual(decoder.push_piece("<0x42>", byte_fallback=True), "B")

    def test_universal_gguf_stream_emits_complete_emoji_once(self):
        vocab = ["go", "<0xF0>", "<0x9F>", "<0x98>", "<0x80>", "<0x41>", "!"]
        kinds = [TYPE_NORMAL, TYPE_BYTE, TYPE_BYTE, TYPE_BYTE, TYPE_BYTE, TYPE_NORMAL, TYPE_NORMAL]
        backend = GGUFSPMTokenizer(vocab, [0.0] * len(vocab), kinds)
        tokenizer = UniversalTokenizer(backend, kind="gguf_spm", tokens=vocab, token_types=kinds)
        ids = list(range(len(vocab)))
        self.assertEqual(list(tokenizer.stream(iter(ids))), ["go", "\U0001f600", "<0x41>", "!"])
        self.assertEqual(tokenizer.stream_all(ids), tokenizer.decode(ids))
