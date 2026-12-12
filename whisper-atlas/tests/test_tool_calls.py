from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.api.tool_calls import parse_assistant_message, parse_tool_calls
from atlas.api.routes_openai import chat_completions


class ToolCallsTests(unittest.TestCase):
    def test_parallel_calls_and_whispercli_consumption(self):
        text = ('Checking.\n<tool_call>{"name":"weather","arguments":{"city":"Paris"}}'
                '</tool_call>\n<tool_call>{"name":"clock","parameters":{}}</tool_call>')
        message = parse_assistant_message(text)
        self.assertEqual(message["content"], "Checking.")
        calls = message["tool_calls"]
        self.assertEqual([c["function"]["name"] for c in calls], ["weather", "clock"])
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Paris"})
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {})
        self.assertNotEqual(calls[0]["id"], calls[1]["id"])
        self.assertEqual(calls[0]["type"], "function")

    def test_literal_tags_nested_arguments_and_preserved_id(self):
        call = {"id": "call_existing", "type": "function", "function": {
            "name": "write", "arguments": json.dumps({"text": "</tool_call>",
                                                     "nested": {"items": [1, True, None]}})}}
        message = parse_assistant_message("<tool_call>" + json.dumps(call) + "</tool_call>")
        self.assertIsNone(message["content"])
        self.assertEqual(message["tool_calls"][0]["id"], "call_existing")
        self.assertEqual(json.loads(message["tool_calls"][0]["function"]["arguments"]),
                         {"text": "</tool_call>", "nested": {"items": [1, True, None]}})

    def test_bare_json_opt_in_and_plain_content(self):
        text = '{"name":"search","arguments":{"q":"atlas"}}'
        self.assertEqual(parse_assistant_message(text)["content"], text)
        self.assertEqual(len(parse_tool_calls(text, allow_json=True)), 1)
        for prose in ("ordinary text", '{"answer":42}', "  spaced text  "):
            self.assertEqual(parse_assistant_message(prose, allow_json=True),
                             {"role": "assistant", "content": prose})
        envelope = '{"tool_calls":[{"name":"one","arguments":{}},{"name":"two","arguments":{}}]}'
        self.assertEqual(len(parse_tool_calls(envelope, allow_json=True)), 2)

    def test_malformed_calls_are_rejected(self):
        invalid = [
            '<tool_call>{"name":"f","arguments":{}}',
            '</tool_call>',
            '<tool_call>{broken}</tool_call>',
            '<tool_call>{"name":"f"}</tool_call>',
            '<tool_call>{"name":"f","arguments":[]}</tool_call>',
            '<tool_call>{"name":"bad name","arguments":{}}</tool_call>',
            '<tool_call>{"name":"f","arguments":{"x":NaN}}</tool_call>',
            '<tool_call>{"name":"f","arguments":{"x":1,"x":2}}</tool_call>',
            '<tool_call>{"name":"f","arguments":{}}junk</tool_call>',
            '<tool_call>[]</tool_call>',
            '<tool_call>{"id":"same","name":"f","arguments":{}}</tool_call>' * 2,
        ]
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_assistant_message(text)

    def test_route_nonstream_and_stream_contract(self):
        output = '<tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>'
        def generate(prompt, params):
            self.assertIn("weather", prompt)
            self.assertIn("tools", params)
            yield from (output[:8], output[8:27], output[27:])
        payload = {"model": "test", "messages": [{"role": "user", "content": "weather?"}],
                   "tools": [{"type": "function", "function": {"name": "weather",
                              "parameters": {"type": "object"}}}]}
        response = chat_completions(payload, generate_fn=generate)
        choice = response["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertIsNone(choice["message"]["content"])
        events = list(chat_completions({**payload, "stream": True}, generate_fn=generate))
        self.assertEqual(events[-1], "data: [DONE]\n\n")
        chunks = [json.loads(event[6:]) for event in events[:-1]]
        delta = chunks[0]["choices"][0]["delta"]["tool_calls"][0]
        self.assertEqual(delta["index"], 0)
        self.assertEqual(json.loads(delta["function"]["arguments"]), {"city": "Paris"})
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_normal_stream_remains_incremental(self):
        def generate(prompt, params):
            yield "first"
            yield "second"
        events = list(chat_completions({"stream": True}, generate_fn=generate))
        chunks = [json.loads(event[6:]) for event in events[:-1]]
        self.assertEqual([c["choices"][0]["delta"].get("content") for c in chunks[:-1]],
                         ["first", "second"])
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_sdk_response_model(self):
        from openai.types.chat import ChatCompletion
        response = chat_completions(
            {"model": "test"}, generate_fn=lambda p, c: iter([
                '<tool_call>{"name":"search","arguments":{"q":"atlas"}}</tool_call>']))
        completion = ChatCompletion(**response)
        call = completion.choices[0].message.tool_calls[0]
        self.assertEqual(call.function.name, "search")
        self.assertEqual(json.loads(call.function.arguments), {"q": "atlas"})
        self.assertEqual(completion.choices[0].finish_reason, "tool_calls")

    def test_stream_reports_invalid_model_call(self):
        events = list(chat_completions(
            {"stream": True, "tools": [{"type": "function"}]},
            generate_fn=lambda p, c: iter(['<tool_call>{"name":"bad"}</tool_call>'])))
        error = json.loads(events[0][6:])["error"]
        self.assertEqual(error["code"], "invalid_tool_call")
        self.assertIn("missing arguments", error["message"])
        self.assertEqual(events[-1], "data: [DONE]\n\n")

    def test_live_sdk_http_and_stream(self):
        import threading
        from openai import OpenAI
        from atlas.api.openai_http import create_openai_server

        output = '<tool_call>{"name":"search","arguments":{"q":"atlas"}}</tool_call>'
        server = create_openai_server(
            generate_fn=lambda p, c: iter([output[:10], output[10:]]), model_provider=[])
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with OpenAI(base_url=f"http://127.0.0.1:{server.server_address[1]}/v1",
                        api_key="local-test", max_retries=0, timeout=5) as client:
                kwargs = {"model": "test", "messages": [{"role": "user", "content": "search"}],
                          "tools": [{"type": "function", "function": {"name": "search",
                                     "parameters": {"type": "object"}}}]}
                reply = client.chat.completions.create(**kwargs)
                call = reply.choices[0].message.tool_calls[0]
                self.assertEqual(call.function.name, "search")
                self.assertEqual(json.loads(call.function.arguments), {"q": "atlas"})
                with client.chat.completions.create(**kwargs, stream=True) as stream:
                    chunks = list(stream)
                self.assertEqual(chunks[0].choices[0].delta.tool_calls[0].function.name, "search")
                self.assertEqual(chunks[-1].choices[0].finish_reason, "tool_calls")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)
        self.assertFalse(thread.is_alive())


if __name__ == "__main__":
    unittest.main()
