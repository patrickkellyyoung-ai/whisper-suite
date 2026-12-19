"""OpenAI Python SDK compatibility suite: sync, async and streaming (ATLAS3-116).

A real HTTP server (stdlib ``ThreadingHTTPServer`` on an ephemeral port) routes
``POST /v1/completions`` to the native legacy handler (ATLAS3-102). The tests
use the actual ``openai`` SDK clients, ``OpenAI`` and ``AsyncOpenAI``, so the
wire format is checked by the SDK's own parsers. Streaming goes over real SSE.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\native\text"
for p in (HERE, TEXT):
    if p not in sys.path:
        sys.path.insert(0, p)

openai = pytest.importorskip("openai")

import legacy_completions as lc  # noqa: E402
import spm_tokenizer as sp  # noqa: E402

S = sp.SPACE
CHARS = "abcdefghilmnoprstuwy"
REPLY = "hello there friend"


def make_tokenizer():
    vocab = [(S, -2.0)] + [(c, -4.0 - i * 0.01) for i, c in enumerate(CHARS)]
    vocab += [(S + c, -3.0 - i * 0.01) for i, c in enumerate(CHARS)]
    vocab += [(sp.byte_piece(b), -30.0) for b in range(256)]
    return sp.UnigramTokenizer(vocab)


class Engine:
    def __init__(self):
        self.tok = make_tokenizer()

    def encode(self, text):
        return self.tok.encode(text).ids

    def decode(self, ids):
        return self.tok.decode(ids)

    def generate(self, prompt_ids, max_tokens, temperature, top_p, seed):
        full = self.encode(REPLY)
        if len(full) > max_tokens:
            return full[:max_tokens], "length"
        return full, "eos"


ENGINE = Engine()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # keep test output quiet
        pass

    def _json(self, status, payload):
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        if self.path != "/v1/completions":
            return self._json(404, {"error": {"message": "not found", "type": "not_found"}})
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": {"message": "invalid JSON",
                                              "type": "invalid_request_error"}})
        status, out = lc.handle_completions(body, ENGINE, now=lambda: 1700000000)
        if not isinstance(out, dict) and hasattr(out, "__iter__"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            for chunk in out:
                self.wfile.write(chunk.encode())
                self.wfile.flush()
            self.close_connection = True
            return
        return self._json(status, out)


@pytest.fixture(scope="module")
def base_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


@pytest.fixture
def client(base_url):
    return openai.OpenAI(base_url=base_url, api_key="test-key", max_retries=0)


@pytest.fixture
def aclient(base_url):
    return openai.AsyncOpenAI(base_url=base_url, api_key="test-key", max_retries=0)


# ---- sync client -------------------------------------------------------------------------

def test_sync_completion_returns_text(client):
    r = client.completions.create(model="atlas-native", prompt="hi", max_tokens=64)
    assert r.object == "text_completion"
    assert r.choices[0].text == REPLY
    assert r.choices[0].finish_reason == "stop"


def test_sync_usage_is_populated(client):
    r = client.completions.create(model="atlas-native", prompt="hi", max_tokens=64)
    assert r.usage.total_tokens == r.usage.prompt_tokens + r.usage.completion_tokens
    assert r.usage.completion_tokens == len(ENGINE.encode(REPLY))


def test_sync_max_tokens_gives_length_finish(client):
    r = client.completions.create(model="atlas-native", prompt="hi", max_tokens=2)
    assert r.choices[0].finish_reason == "length"


def test_sync_stop_sequence(client):
    r = client.completions.create(model="atlas-native", prompt="hi", max_tokens=64,
                                  stop="there")
    assert r.choices[0].text == "hello "
    assert r.choices[0].finish_reason == "stop"


def test_sync_n_returns_several_choices(client):
    r = client.completions.create(model="atlas-native", prompt="hi", max_tokens=8, n=3)
    assert [c.index for c in r.choices] == [0, 1, 2]


def test_sync_batch_prompts(client):
    r = client.completions.create(model="atlas-native", prompt=["a", "b"], max_tokens=8)
    assert len(r.choices) == 2


def test_sync_token_id_prompt(client):
    r = client.completions.create(model="atlas-native", prompt=[1, 2, 3], max_tokens=8)
    # 8 tokens is less than the full reply, so the output is a prefix and finish is length.
    assert REPLY.startswith(r.choices[0].text) and r.choices[0].text
    assert r.choices[0].finish_reason == "length"
    assert r.usage.prompt_tokens == 3


def test_sync_server_error_raises_bad_request(client):
    with pytest.raises(openai.BadRequestError) as info:
        client.completions.create(model="atlas-native", prompt="hi", suffix="x")
    assert info.value.status_code == 400


def test_sync_invalid_temperature_raises(client):
    with pytest.raises(openai.BadRequestError):
        client.completions.create(model="atlas-native", prompt="hi", temperature=5)


def test_sync_unknown_path_raises_not_found(base_url):
    c = openai.OpenAI(base_url=base_url.replace("/v1", "/v2"), api_key="k", max_retries=0)
    with pytest.raises(openai.NotFoundError):
        c.completions.create(model="atlas-native", prompt="hi")


# ---- streaming --------------------------------------------------------------------------------

def test_sync_stream_joins_to_full_text(client):
    stream = client.completions.create(model="atlas-native", prompt="hi", max_tokens=64,
                                       stream=True)
    chunks = list(stream)
    text = "".join(c.choices[0].text for c in chunks)
    assert text == REPLY


def test_sync_stream_last_chunk_has_finish_reason(client):
    chunks = list(client.completions.create(model="atlas-native", prompt="hi",
                                            max_tokens=64, stream=True))
    assert chunks[-1].choices[0].finish_reason in ("stop", "length")


def test_sync_stream_chunks_share_id(client):
    chunks = list(client.completions.create(model="atlas-native", prompt="hi",
                                            max_tokens=64, stream=True))
    assert len({c.id for c in chunks}) == 1


def test_sync_stream_with_stop(client):
    chunks = list(client.completions.create(model="atlas-native", prompt="hi",
                                            max_tokens=64, stream=True, stop="there"))
    assert "".join(c.choices[0].text for c in chunks) == "hello "


# ---- async client ------------------------------------------------------------------------------

def test_async_completion(base_url):
    async def main():
        c = openai.AsyncOpenAI(base_url=base_url, api_key="k", max_retries=0)
        r = await c.completions.create(model="atlas-native", prompt="hi", max_tokens=64)
        await c.close()
        return r

    r = asyncio.run(main())
    assert r.choices[0].text == REPLY


def test_async_stream_joins_to_full_text(base_url):
    async def main():
        c = openai.AsyncOpenAI(base_url=base_url, api_key="k", max_retries=0)
        stream = await c.completions.create(model="atlas-native", prompt="hi",
                                            max_tokens=64, stream=True)
        parts = []
        async for chunk in stream:
            parts.append(chunk.choices[0].text)
        await c.close()
        return "".join(parts)

    assert asyncio.run(main()) == REPLY


def test_async_error_raises_bad_request(base_url):
    async def main():
        c = openai.AsyncOpenAI(base_url=base_url, api_key="k", max_retries=0)
        try:
            await c.completions.create(model="atlas-native", prompt="hi", best_of=2)
        finally:
            await c.close()

    with pytest.raises(openai.BadRequestError):
        asyncio.run(main())


def test_async_concurrent_requests(base_url):
    async def main():
        c = openai.AsyncOpenAI(base_url=base_url, api_key="k", max_retries=0)
        rs = await asyncio.gather(*[
            c.completions.create(model="atlas-native", prompt=f"p{i}", max_tokens=64)
            for i in range(4)])
        await c.close()
        return rs

    rs = asyncio.run(main())
    assert len(rs) == 4 and all(r.choices[0].text == REPLY for r in rs)


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-116-R2 PASS")
    raise SystemExit(code)
