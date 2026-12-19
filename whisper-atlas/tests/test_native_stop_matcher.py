"""Verify bounded text and ID stop matching with real completion orchestration."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.api.routes_openai import GeneratorCompletionEngine, completions
from atlas.engine.generator import _GoldenModelBackend
from atlas.native.text.stop_matcher import TextStopMatcher, TokenStopMatcher


class NativeStopMatcherTests(unittest.TestCase):
    def test_text_stop_never_leaks_at_any_split(self):
        source = "answer<STOP>discard"
        for split in range(len(source) + 1):
            with self.subTest(split=split):
                matcher = TextStopMatcher(["<STOP>", "discard"])
                first, _ = matcher.feed(source[:split])
                second, stopped = matcher.feed(source[split:])
                self.assertTrue(stopped)
                self.assertEqual(first + second + matcher.flush(), "answer")
        incomplete = TextStopMatcher(["<STOP>"])
        self.assertEqual(incomplete.feed("answer<ST"), ("answer", False))
        self.assertEqual(incomplete.flush(), "<ST")

    def test_token_matcher_releases_failed_prefix_and_suppresses_match(self):
        matcher = TokenStopMatcher([(1, 2, 1, 3), (2, 2)])
        output = [token for item in (9, 1, 2, 1, 2, 2, 5) for token in matcher.feed(item)]
        self.assertEqual(output, [9, 1, 2, 1])
        self.assertEqual(matcher.reason, "stop")
        self.assertEqual(matcher.flush(), ())

    def test_eos_releases_unmatched_prefix_and_never_appears_in_output(self):
        matcher = TokenStopMatcher([(7, 9)], eos_ids=(9,))
        self.assertEqual(matcher.feed(7), ())
        self.assertEqual(matcher.feed(9), (7,))
        self.assertEqual(matcher.reason, "eos")
        self.assertEqual(matcher.feed(10), ())
        with self.assertRaises(ValueError):
            TokenStopMatcher([()])

    def test_real_completion_engine_stops_mid_token_for_json_and_sse(self):
        engine = GeneratorCompletionEngine(_GoldenModelBackend())
        payload = {"model": "golden", "prompt": [1], "max_tokens": 8, "temperature": 0, "stop": "lo wor"}
        response = completions(payload, engine)
        self.assertEqual(response["choices"][0]["text"], "Hel")
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        self.assertEqual(response["usage"]["completion_tokens"], 3)

        frames = list(completions({**payload, "stream": True}, engine))
        self.assertEqual(frames[-1], "data: [DONE]\n\n")
        choices = [json.loads(frame[6:])["choices"][0] for frame in frames[:-1]]
        self.assertEqual("".join(choice["text"] for choice in choices), "Hel")
        self.assertEqual(choices[-1]["finish_reason"], "stop")
