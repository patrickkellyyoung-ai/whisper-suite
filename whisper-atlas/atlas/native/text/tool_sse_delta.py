"""Split completed function tool calls into OpenAI-compatible SSE deltas."""
from __future__ import annotations

import json
import sys
import unittest
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.native.text.sse_chat_stream import format_sse, make_chunk


def tool_call_deltas(calls: Sequence[Mapping], *, max_fragment_chars: int = 1024) -> Iterator[dict]:
    """Emit each call's identity once, then argument-only continuations.

    The producer owns model-output parsing; this encoder preserves the
    arguments string exactly and never executes a call.
    """
    if type(max_fragment_chars) is not int or max_fragment_chars < 1:
        raise ValueError("max_fragment_chars must be a positive integer")
    prepared = []
    seen = set()
    for call in calls:
        function = call.get("function")
        call_id = call.get("id")
        if (call.get("type") != "function" or not isinstance(function, Mapping)
                or not isinstance(call_id, str) or not call_id or call_id in seen):
            raise ValueError("Each tool call must have a unique ID and a function")
        name, arguments = function.get("name"), function.get("arguments")
        if not isinstance(name, str) or not name or not isinstance(arguments, str):
            raise ValueError("Function name and serialized arguments must be strings")
        seen.add(call_id)
        prepared.append((call_id, name, arguments))

    for index, (call_id, name, arguments) in enumerate(prepared):
        yield {"index": index, "id": call_id, "type": "function",
               "function": {"name": name, "arguments": arguments[:max_fragment_chars]}}
        for offset in range(max_fragment_chars, len(arguments), max_fragment_chars):
            yield {"index": index, "function": {"arguments": arguments[offset:offset + max_fragment_chars]}}


def stream_tool_calls(
    calls: Sequence[Mapping], *, completion_id: str, model: str, created: int,
    max_fragment_chars: int = 1024,
) -> Iterator[str]:
    """Emit assistant tool deltas, finish_reason, and the SSE done sentinel."""
    if not calls:
        raise ValueError("Expected at least one tool call")
    for chunk_index, call_delta in enumerate(tool_call_deltas(calls, max_fragment_chars=max_fragment_chars)):
        delta = {"tool_calls": [call_delta]}
        if chunk_index == 0:
            delta["role"] = "assistant"
        yield format_sse(make_chunk(completion_id, model, created, delta))
    yield format_sse(make_chunk(completion_id, model, created, {}, "tool_calls"))
    yield "data: [DONE]\n\n"


class ToolDeltaTests(unittest.TestCase):
    def test_wire_roundtrip_preserves_parallel_call_indices_and_unicode(self):
        args = ['{"city":"Qu\\u00e9bec"}', '{"note":"line\\n\U0001f680"}']
        calls = [{"id": f"call_{i}", "type": "function", "function": {"name": f"lookup_{i}", "arguments": text}}
                 for i, text in enumerate(args)]
        events = list(stream_tool_calls(calls, completion_id="chatcmpl-test", model="local", created=12,
                                        max_fragment_chars=3))
        self.assertEqual(events[-1], "data: [DONE]\n\n")
        self.assertTrue(all(event.startswith("data: ") and event.endswith("\n\n") for event in events))
        payloads = [json.loads(event[6:]) for event in events[:-1]]
        self.assertEqual({item["id"] for item in payloads}, {"chatcmpl-test"})
        choices = [item["choices"][0] for item in payloads]
        self.assertEqual(choices[0]["delta"]["role"], "assistant")
        self.assertEqual(choices[-1], {"index": 0, "delta": {}, "finish_reason": "tool_calls"})
        identities = {}
        fragments = {0: [], 1: []}
        for choice in choices[:-1]:
            delta = choice["delta"]["tool_calls"][0]
            i = delta["index"]
            if not fragments[i]:
                identities[i] = (delta["id"], delta["function"]["name"])
            else:
                self.assertEqual(set(delta), {"index", "function"})
                self.assertEqual(set(delta["function"]), {"arguments"})
            fragment = delta["function"]["arguments"]
            self.assertLessEqual(len(fragment), 3)
            fragments[i].append(fragment)
        self.assertEqual(identities, {0: ("call_0", "lookup_0"), 1: ("call_1", "lookup_1")})
        self.assertEqual(["".join(fragments[i]) for i in range(2)], args)

    def test_rejects_bad_batch_before_issuing_partial_sse(self):
        call = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        for calls, limit in (([call, call], 2), ([call, {}], 2), ([call], 0), ([], 2)):
            with self.subTest(calls=calls, limit=limit), self.assertRaises(ValueError):
                next(stream_tool_calls(calls, completion_id="id", model="local", created=0,
                                       max_fragment_chars=limit))


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ToolDeltaTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("ATLAS3_112_R2_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
