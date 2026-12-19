"""Tests for atlas/native/text/tool_call_parser.py (ATLAS3-090-R2).

Feeds realistic OpenAI-style SSE streams split at every byte position and at
random cut points, checks that multi-byte UTF-8 and JSON strings split across
chunks reassemble, and checks that malformed streams fail loudly.

Run:  python -I atlas\\native\\text\\test_tool_call_parser.py   (prints ATLAS3-090-R2 PASS)
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import tool_call_parser as tp  # noqa: E402

STREAM = (
    b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function",'
    b'"function":{"name":"get_weather","arguments":""}}]}}]}\n\n'
    b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\\"city\\":\\"Oslo"}}]}}]}\n\n'
    b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\u00e5\\",\\"unit\\":\\"c\\"}"}}]}}]}\n\n'
    b'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_b","type":"function",'
    b'"function":{"name":"lookup","arguments":"{\\"q\\":\\"caf\\u00e9\\"}"}}]}}]}\n\n'
    b"data: [DONE]\n\n"
)


def parse_split(data: bytes, cuts):
    p = tp.StreamingToolCallParser()
    prev = 0
    for c in sorted(set(cuts)) + [len(data)]:
        p.feed_bytes(data[prev:c])
        prev = c
    return p.finish()


class StreamParsingTests(unittest.TestCase):
    def test_whole_stream_parses_two_calls_in_index_order(self):
        calls = parse_split(STREAM, [])
        self.assertEqual([c.index for c in calls], [0, 1])
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].id, "call_a")
        self.assertEqual(calls[0].arguments, {"city": "Osloå", "unit": "c"})
        self.assertEqual(calls[1].arguments, {"q": "café"})

    def test_every_single_byte_split_gives_the_same_result(self):
        expected = parse_split(STREAM, [])
        for cut in range(1, len(STREAM)):
            got = parse_split(STREAM, [cut])
            self.assertEqual([(c.index, c.name, c.arguments) for c in got],
                             [(c.index, c.name, c.arguments) for c in expected], msg=f"cut at {cut}")

    def test_one_byte_at_a_time(self):
        p = tp.StreamingToolCallParser()
        for i in range(len(STREAM)):
            p.feed_bytes(STREAM[i:i + 1])
        calls = p.finish()
        self.assertEqual(calls[0].arguments, {"city": "Osloå", "unit": "c"})

    def test_random_cut_points(self):
        rng = random.Random(7)
        expected = parse_split(STREAM, [])
        for _ in range(200):
            cuts = rng.sample(range(1, len(STREAM)), rng.randint(1, 30))
            got = parse_split(STREAM, cuts)
            self.assertEqual(got[1].arguments, expected[1].arguments)

    def test_multibyte_utf8_split_inside_character(self):
        # The e-acute in "cafe" is two bytes; cut between them.
        pos = STREAM.index("caf".encode()) + 3
        calls = parse_split(STREAM, [pos])
        self.assertEqual(calls[1].arguments, {"q": "café"})

    def test_comments_and_unknown_fields_are_ignored(self):
        stream = b": keep-alive\n\nevent: message\n" + STREAM
        self.assertEqual(len(parse_split(stream, [])), 2)

    def test_crlf_line_endings(self):
        stream = STREAM.replace(b"\n", b"\r\n")
        self.assertEqual(parse_split(stream, [])[0].name, "get_weather")

    def test_trailing_event_without_newline_is_still_read(self):
        stream = STREAM.rstrip(b"\n")
        calls = parse_split(stream, [])
        self.assertEqual(len(calls), 2)

    def test_done_is_required_to_be_last(self):
        p = tp.StreamingToolCallParser()
        p.feed_bytes(STREAM)
        with self.assertRaises(tp.ToolCallStreamError):
            p.feed_bytes(b'data: {"choices":[]}\n\n')


class DeltaApiTests(unittest.TestCase):
    def test_feed_delta_accumulates_arguments(self):
        p = tp.StreamingToolCallParser()
        p.feed_delta([{"index": 0, "id": "x", "function": {"name": "f", "arguments": "{\"a\":"}}])
        self.assertEqual(p.partial_arguments(0), "{\"a\":")
        p.feed_delta([{"index": 0, "function": {"arguments": "1}"}}])
        self.assertEqual(p.partial_arguments(0), "{\"a\":1}")
        self.assertEqual(p.finish()[0].arguments, {"a": 1})

    def test_none_and_empty_deltas_are_no_ops(self):
        p = tp.StreamingToolCallParser()
        p.feed_delta(None)
        p.feed_delta([])
        self.assertEqual(p.finish(), [])


class MalformedStreamTests(unittest.TestCase):
    def test_incomplete_arguments_rejected(self):
        bad = STREAM.replace(b'\\",\\"unit\\":\\"c\\"}"', b"")
        with self.assertRaises(tp.ToolCallStreamError):
            parse_split(bad, [])

    def test_invalid_sse_json_rejected(self):
        with self.assertRaises(tp.ToolCallStreamError):
            parse_split(b"data: {not json\n\n", [])

    def test_missing_name_rejected(self):
        p = tp.StreamingToolCallParser()
        p.feed_delta([{"index": 0, "id": "x", "function": {"arguments": "{}"}}])
        with self.assertRaises(tp.ToolCallStreamError):
            p.finish()

    def test_missing_id_rejected(self):
        p = tp.StreamingToolCallParser()
        p.feed_delta([{"index": 0, "function": {"name": "f", "arguments": "{}"}}])
        with self.assertRaises(tp.ToolCallStreamError):
            p.finish()

    def test_no_arguments_rejected(self):
        p = tp.StreamingToolCallParser()
        p.feed_delta([{"index": 0, "id": "x", "function": {"name": "f"}}])
        with self.assertRaises(tp.ToolCallStreamError):
            p.finish()

    def test_renaming_mid_stream_rejected(self):
        p = tp.StreamingToolCallParser()
        p.feed_delta([{"index": 0, "id": "x", "function": {"name": "f", "arguments": "{}"}}])
        with self.assertRaises(tp.ToolCallStreamError):
            p.feed_delta([{"index": 0, "function": {"name": "g"}}])

    def test_bad_index_types_rejected(self):
        p = tp.StreamingToolCallParser()
        with self.assertRaises(tp.ToolCallStreamError):
            p.feed_delta([{"id": "x"}])
        with self.assertRaises(tp.ToolCallStreamError):
            p.feed_delta([{"index": True, "id": "x"}])
        with self.assertRaises(tp.ToolCallStreamError):
            p.feed_delta([{"index": -1, "id": "x"}])

    def test_non_string_argument_fragment_rejected(self):
        p = tp.StreamingToolCallParser()
        with self.assertRaises(tp.ToolCallStreamError):
            p.feed_delta([{"index": 0, "id": "x", "function": {"name": "f", "arguments": {"a": 1}}}])

    def test_no_tool_calls_is_an_empty_result(self):
        p = tp.StreamingToolCallParser()
        p.feed_bytes(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n')
        self.assertEqual(p.finish(), [])


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("ATLAS3-090-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
