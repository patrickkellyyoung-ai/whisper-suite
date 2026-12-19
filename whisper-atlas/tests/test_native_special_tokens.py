"""Special token matching and lossless GGUF tokenization integration."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.native.text.special_tokens import SpecialTokenTrie
from atlas.tokenizer.gguf_tok import GgufBpeTokenizer, TYPE_CONTROL, TYPE_NORMAL, TYPE_USER_DEFINED, bytes_to_unicode


class SpecialTokenTests(unittest.TestCase):
    def test_longest_literal_match_and_failed_prefix(self):
        trie = SpecialTokenTrie({"ab": 0, "abcd": 13, "[x]+": 22, "\u03b1!": 30})
        actual = list(trie.split("a?abxabcd[x]+\u03b1!a"))
        self.assertEqual(actual, [
            ("a?", None), ("ab", 0), ("x", None), ("abcd", 13),
            ("[x]+", 22), ("\u03b1!", 30), ("a", None),
        ])
        self.assertEqual(list(trie.split("abc")), [("ab", 0), ("c", None)])

    def test_unmatched_and_empty_input_never_produce_empty_spans(self):
        self.assertEqual(list(SpecialTokenTrie({}).split("abcd")), [("abcd", None)])
        self.assertEqual(list(SpecialTokenTrie({"ab": 42}).split("a")), [("a", None)])
        self.assertEqual(list(SpecialTokenTrie({"ab": 42}).split("")), [])
        for tokens in ({"": 0}, {"x": -1}, {"x": True}):
            with self.assertRaises(ValueError):
                SpecialTokenTrie(tokens)

    def test_real_bpe_keeps_control_tokens_atomic_only_when_enabled(self):
        normal = list(bytes_to_unicode().values())
        specials = ["<|im_start|>", "<|im_start|>system", "<|end|>"]
        kinds = [TYPE_NORMAL] * len(normal) + [TYPE_CONTROL, TYPE_USER_DEFINED, TYPE_CONTROL]
        tokenizer = GgufBpeTokenizer(normal + specials, [], token_types=kinds)
        name, end = len(normal) + 1, len(normal) + 2
        text = "a<|im_start|>system<|end|>\u03b2<|im_start"
        ids = tokenizer.encode(text)
        self.assertEqual([token for token in ids if token >= len(normal)], [name, end])
        self.assertEqual(tokenizer.decode(ids), text)
        self.assertEqual(tokenizer.decode(ids, skip_special=True), "a\u03b2<|im_start")
        literal_ids = tokenizer.encode(text, parse_special=False)
        self.assertTrue(all(token < len(normal) for token in literal_ids))
        self.assertEqual(tokenizer.decode(literal_ids), text)
