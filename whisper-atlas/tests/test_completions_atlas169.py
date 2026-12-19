"""Real tests for ``POST /v1/completions`` (ATLAS-169).

Acceptance: "produces real tokens matching engine".

The engine under the endpoint is the real ``StreamingGenerator``. For the
headline tests it drives the **real golden Llama** (``TorchCudaModel`` on CPU,
loaded from the golden safetensors) and the result is checked two ways: against
the same ``StreamingGenerator`` run directly on the same model, and against the
fixture's authoritative ``expected_greedy_next_8`` from ``reference_outputs.json``.
Stop / EOS / cancel / failure semantics use the engine's own deterministic
``_GoldenModelBackend`` ("Hello world <rocket>!") because its text is known; a real HTTP
server on a real socket proves the SSE framing end to end.

Run: ``python tests/test_completions_atlas169.py`` (prints the pass token) or
``python -m pytest tests/test_completions_atlas169.py``. Needs ``torch`` (the
system Python has it); everything runs on CPU.
"""

from __future__ import annotations

import http.client
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import warnings  # noqa: E402

warnings.filterwarnings("ignore", message="The given buffer is not writable")

from atlas.api import routes_openai as R  # noqa: E402
from atlas.api.routes_openai import (  # noqa: E402
    CompletionRequestError,
    GeneratorCompletionEngine,
    completions,
    handle_completions_route,
    parse_completion_request,
)
from atlas.cancellation import CancellationToken  # noqa: E402
from atlas.engine.generator import GenerationConfig, StreamingGenerator, _GoldenModelBackend  # noqa: E402
from atlas.interfaces import TokenizerAdapter  # noqa: E402
from atlas.native.text.stop_matcher import TextStopMatcher  # noqa: E402

GOLDEN = ROOT / "fixtures" / "golden_llama_tiny"
REF = json.loads((GOLDEN / "reference_outputs.json").read_text(encoding="utf-8"))
PROMPT_IDS: List[int] = REF["prompt_ids"]
EXPECTED8: List[int] = REF["expected_greedy_next_8"]
ROCKET = "\U0001f680"
HELLO = f"Hello world {ROCKET}!"


# --- real model + engine adapters -------------------------------------------

class RealModelBackend:
    """`ModelBackend` over the real golden Llama (full-sequence forward per step, CPU)."""

    vocab_size = 256  # the golden vocabulary: one id per byte

    def __init__(self, model: Any) -> None:
        self.model = model
        self._ids: List[int] = []
        self.prefills = 0

    def prefill(self, prompt_tokens: Sequence[int]) -> Sequence[float]:
        self.prefills += 1
        self._ids = list(prompt_tokens)
        return self.model.forward(self._ids)[-1].float().cpu().tolist()

    def decode_step(self, token_id: int) -> Sequence[float]:
        self._ids.append(token_id)
        return self.model.forward(self._ids)[-1].float().cpu().tolist()

    def token_to_bytes(self, token_id: int) -> bytes:
        return bytes([token_id])


class ByteTokenizer(TokenizerAdapter):
    """The golden vocabulary is 256 ids: id == byte value."""

    def encode(self, text: str) -> List[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: List[int]) -> str:
        return bytes(token_ids).decode("utf-8", errors="replace")

    def eos_token_id(self) -> Optional[int]:
        return None


class SpyBackend(_GoldenModelBackend):
    """The engine's toy backend plus call counters and an optional per-step hook."""

    def __init__(self, fail_at: Optional[int] = None, hook: Any = None) -> None:
        super().__init__()
        self.decode_calls = 0
        self.fail_at, self.hook = fail_at, hook

    def decode_step(self, token_id: int) -> Sequence[float]:
        self.decode_calls += 1
        if self.fail_at is not None and self.decode_calls >= self.fail_at:
            raise RuntimeError("backend exploded")
        if self.hook is not None:
            self.hook(self.decode_calls)
        return super().decode_step(token_id)


_MODEL: Dict[str, Any] = {}


def real_backend() -> RealModelBackend:
    if "model" not in _MODEL:
        from atlas.backends.torch_cuda_model import TorchCudaModel
        from atlas.sources.factory import open_tensor_source

        src = open_tensor_source(GOLDEN / "single_safetensors")
        _MODEL["src"], _MODEL["model"] = src, TorchCudaModel.from_source(src, device="cpu")
    return RealModelBackend(_MODEL["model"])


def real_engine() -> GeneratorCompletionEngine:
    return GeneratorCompletionEngine(real_backend(), ByteTokenizer())


def toy_engine(**kwargs: Any) -> GeneratorCompletionEngine:
    backend = kwargs.pop("backend", None) or SpyBackend()
    return GeneratorCompletionEngine(backend, **kwargs)


def direct(engine: GeneratorCompletionEngine, prompt_ids: List[int], n: int, temperature: float = 0.0,
           seed: Optional[int] = None) -> dict:
    """The engine run with no HTTP layer at all: the ground truth the endpoint must match."""
    cfg = GenerationConfig(max_new_tokens=n, eos_token_ids=engine.eos_token_ids, temperature=temperature, seed=seed)
    toks = list(StreamingGenerator(engine.backend).generate(prompt_ids, cfg))
    return {"ids": [t.token_id for t in toks], "text": "".join(t.text for t in toks), "finish": toks[-1].finish_reason}


def parse_sse(chunks: List[str]) -> List[Any]:
    events: List[Any] = []
    for chunk in chunks:
        assert chunk.startswith("data: ") and chunk.endswith("\n\n"), repr(chunk)
        body = chunk[len("data: "):-2]
        events.append("[DONE]" if body == "[DONE]" else json.loads(body))
    return events


def run_stream(payload: dict, engine: Any, **kwargs: Any) -> List[Any]:
    result = completions(dict(payload, stream=True), engine, **kwargs)
    assert not isinstance(result, dict)
    return parse_sse(list(result))


def _raises(exc_type: Any, fn: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"expected {exc_type.__name__}")


# --- acceptance: real tokens matching the engine ------------------------------

def test_real_model_completion_returns_the_golden_tokens_matching_the_engine():
    engine = real_engine()
    out = completions({"model": "golden-llama", "prompt": PROMPT_IDS, "max_tokens": 8, "temperature": 0,
                       "return_token_ids": True}, engine)
    truth = direct(engine, PROMPT_IDS, 8)
    choice = out["choices"][0]
    assert choice["token_ids"] == EXPECTED8 == truth["ids"]  # the fixture's authority AND the raw engine
    assert choice["text"] == truth["text"] and choice["finish_reason"] == "length"
    assert out["object"] == "text_completion" and out["id"].startswith("cmpl-") and out["model"] == "golden-llama"
    assert out["usage"] == {"prompt_tokens": 5, "completion_tokens": 8, "total_tokens": 13}
    assert choice["index"] == 0 and choice["logprobs"] is None and isinstance(out["created"], int)


def test_real_model_sse_stream_matches_the_json_response_and_the_engine():
    engine = real_engine()
    payload = {"model": "golden-llama", "prompt": PROMPT_IDS, "max_tokens": 8, "temperature": 0, "return_token_ids": True}
    json_out = completions(payload, engine)
    events = run_stream(payload, engine)
    assert events[-1] == "[DONE]"
    body = events[:-1]
    assert all(e["object"] == "text_completion" and e["model"] == "golden-llama" for e in body)
    assert len({e["id"] for e in body}) == 1 and len({e["created"] for e in body}) == 1  # one request, one id
    ids = [i for e in body for i in e["choices"][0]["token_ids"]]
    assert ids == EXPECTED8 == json_out["choices"][0]["token_ids"]
    assert "".join(e["choices"][0]["text"] for e in body) == json_out["choices"][0]["text"] == direct(engine, PROMPT_IDS, 8)["text"]
    assert [e["choices"][0]["finish_reason"] for e in body[:-1]] == [None] * (len(body) - 1)
    assert body[-1]["choices"][0]["finish_reason"] == "length" and body[-1]["choices"][0]["text"] == ""


def test_every_prompt_form_yields_the_same_real_tokens():
    engine = real_engine()
    text_prompt = bytes(PROMPT_IDS).decode("latin-1")  # chr(1) chr(12) '"' '8' 'N' -> utf-8 bytes == the ids (all < 128)
    assert ByteTokenizer().encode(text_prompt) == PROMPT_IDS
    for prompt in (PROMPT_IDS, [PROMPT_IDS], text_prompt, [text_prompt]):
        out = completions({"prompt": prompt, "max_tokens": 8, "temperature": 0, "return_token_ids": True}, engine)
        assert out["choices"][0]["token_ids"] == EXPECTED8, repr(prompt)
        assert out["usage"]["prompt_tokens"] == 5


def test_seeded_sampling_matches_the_engine_and_is_reproducible():
    engine = real_engine()
    payload = {"prompt": PROMPT_IDS, "max_tokens": 8, "temperature": 1.5, "seed": 7, "return_token_ids": True}
    a = completions(payload, engine)["choices"][0]
    b = completions(payload, engine)["choices"][0]
    assert a == b and a["token_ids"] == direct(engine, PROMPT_IDS, 8, temperature=1.5, seed=7)["ids"]
    others = {tuple(completions(dict(payload, seed=s), engine)["choices"][0]["token_ids"]) for s in range(1, 9)}
    assert len(others | {tuple(a["token_ids"])}) > 1, "seed has no effect, so the match above would be vacuous"


def test_default_temperature_samples_and_still_returns_valid_tokens():
    out = completions({"prompt": PROMPT_IDS, "max_tokens": 6, "return_token_ids": True}, real_engine())  # OpenAI default 1.0
    ids = out["choices"][0]["token_ids"]
    assert len(ids) == 6 and all(0 <= i < 256 for i in ids) and out["usage"]["completion_tokens"] == 6


def test_max_tokens_variants_default_and_zero():
    engine = real_engine()
    for n in (1, 3, 8):
        out = completions({"prompt": PROMPT_IDS, "max_tokens": n, "temperature": 0, "return_token_ids": True}, engine)
        assert out["choices"][0]["token_ids"] == EXPECTED8[:n] and out["usage"]["completion_tokens"] == n
    default = completions({"prompt": PROMPT_IDS, "temperature": 0, "return_token_ids": True}, engine)
    assert len(default["choices"][0]["token_ids"]) == R.DEFAULT_COMPLETION_MAX_TOKENS == 16
    zero = completions({"prompt": PROMPT_IDS, "max_tokens": 0}, engine)
    assert zero["choices"][0]["text"] == "" and zero["choices"][0]["finish_reason"] == "length"
    assert zero["usage"] == {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5}


def test_echo_prepends_the_prompt_for_text_and_token_prompts():
    engine = real_engine()
    prompt = "Hi!"
    ids = ByteTokenizer().encode(prompt)
    out = completions({"prompt": prompt, "max_tokens": 4, "temperature": 0, "echo": True}, engine)
    plain = completions({"prompt": prompt, "max_tokens": 4, "temperature": 0}, engine)
    assert out["choices"][0]["text"] == prompt + plain["choices"][0]["text"]
    out_ids = completions({"prompt": ids, "max_tokens": 4, "temperature": 0, "echo": True}, engine)
    assert out_ids["choices"][0]["text"] == out["choices"][0]["text"]
    assert out["usage"]["completion_tokens"] == 4  # the echoed prompt is not "completion"
    no_tok = GeneratorCompletionEngine(real_backend())
    assert _raises(CompletionRequestError, completions, {"prompt": ids, "echo": True}, no_tok).code == "tokenizer_unavailable"


def test_concurrent_requests_against_one_backend_never_interleave():
    engine = real_engine()
    prompts = [PROMPT_IDS, [5, 6, 7], [100, 101], [9, 8, 7, 6], PROMPT_IDS, [200], [1, 2, 3, 4, 5, 6], [42, 43]]
    expected = [completions({"prompt": p, "max_tokens": 6, "temperature": 0, "return_token_ids": True}, engine)
                ["choices"][0]["token_ids"] for p in prompts]
    results: List[Any] = [None] * len(prompts)
    errors: List[BaseException] = []

    def work(i: int) -> None:
        try:
            results[i] = completions({"prompt": prompts[i], "max_tokens": 6, "temperature": 0,
                                      "return_token_ids": True}, engine)["choices"][0]["token_ids"]
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(len(prompts))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and results == expected
    assert expected[0] == EXPECTED8[:6]


# --- the HTTP/SSE wire, over a real socket ------------------------------------

def _serve(engine: Any) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        _log_messages: list = []

        def log_message(self, *args):
            self._log_messages.append(args)

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            routed = handle_completions_route("POST", self.path, body, engine)
            if routed is None:
                self.send_response(404)
                self.end_headers()
                return
            status, payload = routed
            if isinstance(payload, dict):
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self.send_response(status)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for chunk in payload:
                    self.wfile.write(chunk.encode("utf-8"))
                    self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_real_http_json_and_sse_roundtrip_over_a_socket():
    engine = real_engine()
    server = _serve(engine)
    try:
        port = server.server_address[1]
        payload = {"prompt": PROMPT_IDS, "max_tokens": 8, "temperature": 0, "return_token_ids": True}

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn.request("POST", "/v1/completions", json.dumps(payload), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        got = json.loads(resp.read())
        assert resp.status == 200 and resp.getheader("Content-Type") == "application/json"
        assert got["choices"][0]["token_ids"] == EXPECTED8
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn.request("POST", "/v1/completions", json.dumps(dict(payload, stream=True)), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200 and resp.getheader("Content-Type") == "text/event-stream"
        raw = resp.read().decode("utf-8")
        conn.close()
        blocks = [b for b in raw.split("\n\n") if b]
        assert all(b.startswith("data: ") for b in blocks) and blocks[-1] == "data: [DONE]"
        events = [json.loads(b[6:]) for b in blocks[:-1]]
        assert [i for e in events for i in e["choices"][0]["token_ids"]] == EXPECTED8

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn.request("POST", "/v1/completions", "{not json", {"Content-Type": "application/json"})
        resp = conn.getresponse()
        err = json.loads(resp.read())
        assert resp.status == 400 and err["error"]["code"] == "invalid_request_error" and "not valid JSON" in err["error"]["message"]
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


# --- stop sequences, EOS, finish reasons (engine toy backend, known text) -----

def test_toy_engine_baseline_text_is_what_the_tests_assume():
    out = completions({"prompt": [1], "max_tokens": 8, "temperature": 0, "return_token_ids": True}, toy_engine())
    assert out["choices"][0]["text"] == HELLO and out["choices"][0]["token_ids"] == [2, 3, 4, 5, 6, 7, 8, 9]


def test_eos_token_ends_generation_and_is_neither_emitted_nor_counted():
    engine = toy_engine(eos_token_ids=(9,))
    out = completions({"prompt": [1], "max_tokens": 20, "temperature": 0, "return_token_ids": True}, engine)
    assert out["choices"][0]["text"] == f"Hello world {ROCKET}" and out["choices"][0]["finish_reason"] == "stop"
    assert out["choices"][0]["token_ids"] == [2, 3, 4, 5, 6, 7, 8]
    assert out["usage"] == {"prompt_tokens": 1, "completion_tokens": 7, "total_tokens": 8}
    events = run_stream({"prompt": [1], "max_tokens": 20, "temperature": 0}, engine)
    assert events[-2]["choices"][0]["finish_reason"] == "stop"
    assert "".join(e["choices"][0]["text"] for e in events[:-1]) == f"Hello world {ROCKET}"


def test_stop_sequence_truncates_and_halts_generation_early():
    full = SpyBackend()
    completions({"prompt": [1], "max_tokens": 8, "temperature": 0}, toy_engine(backend=full))
    spy = SpyBackend()
    out = completions({"prompt": [1], "max_tokens": 8, "temperature": 0, "stop": "wor", "return_token_ids": True},
                      toy_engine(backend=spy))
    assert out["choices"][0]["text"] == "Hello " and out["choices"][0]["finish_reason"] == "stop"
    assert out["choices"][0]["token_ids"] == [2, 3, 4] and out["usage"]["completion_tokens"] == 3
    # StreamingGenerator calls decode_step after every token, so a full 8-token run costs 8 steps;
    # the stopped run produced 3 tokens and must have taken exactly 2 (it never asked for token 4).
    assert full.decode_calls == 8 and spy.decode_calls == 2, (spy.decode_calls, full.decode_calls)


def test_stop_sequence_spanning_tokens_is_matched_and_never_emitted():
    out = completions({"prompt": [1], "max_tokens": 8, "temperature": 0, "stop": "lo wor"}, toy_engine())
    assert out["choices"][0]["text"] == "Hel" and out["choices"][0]["finish_reason"] == "stop"


def test_streaming_holds_back_text_that_might_become_a_stop_sequence():
    events = run_stream({"prompt": [1], "max_tokens": 8, "temperature": 0, "stop": ["rld"]}, toy_engine())
    pieces = [e["choices"][0]["text"] for e in events[:-1]]
    assert "".join(pieces) == "Hello wo" and events[-2]["choices"][0]["finish_reason"] == "stop"
    cumulative = ""
    for piece in pieces:  # the stop text, or any prefix of it past what is safe, never reached the client
        cumulative += piece
        assert "rld" not in cumulative and not cumulative.endswith("r")


def test_stop_prefix_that_never_completes_is_released_at_the_end():
    out = completions({"prompt": [1], "max_tokens": 8, "temperature": 0, "stop": ["worx", "zzz"]}, toy_engine())
    assert out["choices"][0]["text"] == HELLO and out["choices"][0]["finish_reason"] == "length"


def test_multiple_stops_earliest_wins_and_final_token_stop():
    assert completions({"prompt": [1], "max_tokens": 8, "temperature": 0, "stop": ["xyz", "ld", "!"]}, toy_engine()
                       )["choices"][0]["text"] == "Hello wor"
    assert completions({"prompt": [1], "max_tokens": 8, "temperature": 0, "stop": "!"}, toy_engine()
                       )["choices"][0]["text"] == f"Hello world {ROCKET}"


def test_stop_matcher_unit_behaviour():
    m = TextStopMatcher(("abc",))
    assert m.feed("xa") == ("x", False) and m.feed("b") == ("", False) and m.feed("cd") == ("", True)
    m = TextStopMatcher(("abc",))
    assert m.feed("ab") == ("", False) and m.feed("x") == ("abx", False) and m.flush() == ""
    m = TextStopMatcher(("aab",))
    assert m.feed("aaa") == ("a", False) and m.feed("b") == ("", True)  # overlapping prefix handled
    m = TextStopMatcher(())
    assert m.feed("anything") == ("anything", False)
    m = TextStopMatcher(("zz",))
    m.feed("az")
    assert m.flush() == "z"


# --- cancellation and failures -------------------------------------------------

def test_cancellation_via_is_cancelled_flag_stops_the_stream():
    class Flag:
        is_cancelled = False

    flag = Flag()
    backend = SpyBackend(hook=lambda n: setattr(flag, "is_cancelled", True) if n == 3 else None)
    out = completions({"prompt": [1], "max_tokens": 8, "temperature": 0, "return_token_ids": True},
                      toy_engine(backend=backend), cancel_token=flag)
    assert out["choices"][0]["finish_reason"] == "cancelled"
    assert 0 < out["usage"]["completion_tokens"] < 8 and backend.decode_calls < 7


def test_cancellation_with_the_real_cancellation_token():
    token = CancellationToken()
    backend = SpyBackend(hook=lambda n: token.cancel("client went away") if n == 2 else None)
    out = completions({"prompt": [1], "max_tokens": 8, "temperature": 0}, toy_engine(backend=backend), cancel_token=token)
    assert out["choices"][0]["finish_reason"] == "cancelled" and out["usage"]["completion_tokens"] < 8
    assert token.is_cancelled and token.reason == "client went away"
    token2 = CancellationToken()  # the same on the SSE path: the stream ends cleanly with a cancelled finish
    backend2 = SpyBackend(hook=lambda n: token2.cancel("gone") if n == 2 else None)
    events = run_stream({"prompt": [1], "max_tokens": 8, "temperature": 0}, toy_engine(backend=backend2), cancel_token=token2)
    assert events[-1] == "[DONE]" and events[-2]["choices"][0]["finish_reason"] == "cancelled"


def test_backend_failure_mid_stream_is_reported_in_band_then_done():
    events = run_stream({"prompt": [1], "max_tokens": 8, "temperature": 0}, toy_engine(backend=SpyBackend(fail_at=3)))
    assert events[-1] == "[DONE]"
    err = events[-2]["error"]
    assert err["type"] == "server_error" and "backend exploded" in err["message"]
    assert all("error" not in e for e in events[:-2])  # tokens before the failure were delivered


def test_backend_failure_in_json_mode_is_a_500_with_the_openai_envelope():
    status, payload = handle_completions_route(
        "POST", "/v1/completions", json.dumps({"prompt": [1], "max_tokens": 8, "temperature": 0}),
        toy_engine(backend=SpyBackend(fail_at=2)))
    assert status == 500 and payload["error"]["type"] == "server_error" and "backend exploded" in payload["error"]["message"]


def test_failed_request_releases_the_engine_for_the_next_one():
    engine = toy_engine(backend=SpyBackend(fail_at=2))
    handle_completions_route("POST", "/v1/completions", json.dumps({"prompt": [1], "max_tokens": 8}), engine)
    engine.backend.fail_at = None
    out = completions({"prompt": [1], "max_tokens": 8, "temperature": 0}, engine)  # would deadlock if the lock leaked
    assert out["choices"][0]["text"] == HELLO


def test_abandoned_stream_releases_the_engine_lock_when_closed():
    engine = toy_engine()
    stream = completions({"prompt": [1], "max_tokens": 8, "temperature": 0, "stream": True}, engine)
    next(stream)
    stream.close()  # client disconnected
    out = completions({"prompt": [1], "max_tokens": 8, "temperature": 0}, engine)
    assert out["choices"][0]["text"] == HELLO


# --- validation -----------------------------------------------------------------

BAD_REQUESTS = [
    (None, None, "invalid_request_error"), ([], None, "invalid_request_error"), ("text", None, "invalid_request_error"),
    ({}, "prompt", "invalid_request_error"), ({"prompt": None}, "prompt", "invalid_request_error"),
    ({"prompt": ""}, "prompt", "invalid_request_error"), ({"prompt": []}, "prompt", "invalid_request_error"),
    ({"prompt": 5}, "prompt", "invalid_request_error"), ({"prompt": [1, "a"]}, "prompt", "invalid_request_error"),
    ({"prompt": [1, -2]}, "prompt", "invalid_request_error"), ({"prompt": [True]}, "prompt", "invalid_request_error"),
    ({"prompt": ["a", "b"]}, "prompt", "invalid_request_error"), ({"prompt": [[1], [2]]}, "prompt", "invalid_request_error"),
    ({"prompt": [1], "model": ""}, "model", "invalid_request_error"), ({"prompt": [1], "model": 3}, "model", "invalid_request_error"),
    ({"prompt": [1], "max_tokens": -1}, "max_tokens", "invalid_request_error"),
    ({"prompt": [1], "max_tokens": 1.5}, "max_tokens", "invalid_request_error"),
    ({"prompt": [1], "max_tokens": True}, "max_tokens", "invalid_request_error"),
    ({"prompt": [1], "max_tokens": "8"}, "max_tokens", "invalid_request_error"),
    ({"prompt": [1], "max_tokens": R.MAX_COMPLETION_TOKENS + 1}, "max_tokens", "invalid_request_error"),
    ({"prompt": [1], "temperature": -0.1}, "temperature", "invalid_request_error"),
    ({"prompt": [1], "temperature": 2.1}, "temperature", "invalid_request_error"),
    ({"prompt": [1], "temperature": "hot"}, "temperature", "invalid_request_error"),
    ({"prompt": [1], "seed": 1.5}, "seed", "invalid_request_error"),
    ({"prompt": [1], "stream": "yes"}, "stream", "invalid_request_error"),
    ({"prompt": [1], "stream_options": {"include_usage": True}}, "stream_options", "invalid_request_error"),
    ({"prompt": [1], "stream": True, "stream_options": {"include_usage": "y"}}, "stream_options", "invalid_request_error"),
    ({"prompt": [1], "stop": ""}, "stop", "invalid_request_error"), ({"prompt": [1], "stop": []}, "stop", "invalid_request_error"),
    ({"prompt": [1], "stop": [1]}, "stop", "invalid_request_error"),
    ({"prompt": [1], "stop": ["a", "b", "c", "d", "e"]}, "stop", "invalid_request_error"),
    ({"prompt": [1], "echo": "true"}, "echo", "invalid_request_error"),
    ({"prompt": [1], "return_token_ids": 1}, "return_token_ids", "invalid_request_error"),
    ({"prompt": [1], "n": 2}, "n", "unsupported_parameter"), ({"prompt": [1], "best_of": 3}, "best_of", "unsupported_parameter"),
    ({"prompt": [1], "top_p": 0.9}, "top_p", "unsupported_parameter"),
    ({"prompt": [1], "presence_penalty": 0.5}, "presence_penalty", "unsupported_parameter"),
    ({"prompt": [1], "frequency_penalty": -1}, "frequency_penalty", "unsupported_parameter"),
    ({"prompt": [1], "logprobs": 5}, "logprobs", "unsupported_parameter"),
    ({"prompt": [1], "suffix": "x"}, "suffix", "unsupported_parameter"),
    ({"prompt": [1], "logit_bias": {"5": 1}}, "logit_bias", "unsupported_parameter"),
]


def test_invalid_and_unsupported_requests_are_400_with_param_and_code():
    engine = toy_engine()
    for payload, param, code in BAD_REQUESTS:
        exc = _raises(CompletionRequestError, completions, payload, engine)
        assert exc.status == 400 and exc.param == param and exc.code == code, (payload, exc.param, exc.code)
        status, body = handle_completions_route("POST", "/v1/completions", json.dumps(payload), engine)
        assert status == 400 and body["error"]["code"] == code and body["error"]["param"] == param, payload
        assert body["error"]["type"] == "invalid_request_error" and body["error"]["message"]


def test_harmless_openai_defaults_are_accepted():
    for extra in ({"n": 1}, {"best_of": 1}, {"top_p": 1}, {"top_p": 1.0}, {"presence_penalty": 0}, {"frequency_penalty": 0.0},
                  {"logprobs": None}, {"suffix": None}, {"logit_bias": {}}, {"user": "someone"}, {"stop": None},
                  {"stream": False}, {"echo": False}, {"seed": None}, {"max_tokens": None}, {"temperature": None}):
        out = completions(dict({"prompt": [1], "max_tokens": 2, "temperature": 0}, **extra), toy_engine())
        assert out["object"] == "text_completion", extra


def test_text_prompt_without_a_tokenizer_and_out_of_vocab_ids_are_400():
    no_tok = toy_engine()
    exc = _raises(CompletionRequestError, completions, {"prompt": "hello"}, no_tok)
    assert exc.code == "tokenizer_unavailable" and exc.status == 400 and exc.param == "prompt"
    exc = _raises(CompletionRequestError, completions, {"prompt": [1, 12]}, no_tok)  # toy vocab is 12 ids: 0..11
    assert "outside the model vocabulary" in exc.message
    real = real_engine()
    assert "outside the model vocabulary of 256" in _raises(CompletionRequestError, completions, {"prompt": [1, 256]}, real).message
    unicode_out = completions({"prompt": "café 日", "max_tokens": 2, "temperature": 0}, real)  # non-ascii text tokenizes fine
    assert unicode_out["usage"]["prompt_tokens"] == len("café 日".encode("utf-8"))

    class Boom(ByteTokenizer):
        def encode(self, text: str) -> List[int]:
            raise ValueError("cannot tokenize")
    assert "could not be tokenized" in _raises(CompletionRequestError, completions, {"prompt": "x"}, toy_engine(tokenizer=Boom())).message


def test_validation_happens_before_a_stream_starts():
    engine = toy_engine()
    for payload in ({"prompt": [1], "stream": True, "max_tokens": -1}, {"stream": True}):
        _raises(CompletionRequestError, completions, payload, engine)  # raised eagerly, not inside the iterator
    status, body = handle_completions_route("POST", "/v1/completions", json.dumps({"stream": True}), engine)
    assert status == 400 and isinstance(body, dict)
    assert engine.backend.decode_calls == 0


def test_stream_options_include_usage_adds_a_usage_chunk_before_done():
    events = run_stream({"prompt": [1], "max_tokens": 8, "temperature": 0, "stream_options": {"include_usage": True}}, toy_engine())
    assert events[-1] == "[DONE]" and events[-2]["choices"] == []
    assert events[-2]["usage"] == {"prompt_tokens": 1, "completion_tokens": 8, "total_tokens": 9}
    plain = run_stream({"prompt": [1], "max_tokens": 8, "temperature": 0}, toy_engine())
    assert all("usage" not in e for e in plain[:-1])


# --- routing ----------------------------------------------------------------------

def test_route_handler_paths_methods_and_bodies():
    engine = toy_engine()
    assert handle_completions_route("POST", "/v1/models", b"{}", engine) is None
    assert handle_completions_route("POST", "/v1/chat/completions", b"{}", engine) is None
    assert handle_completions_route("POST", "/v1/completionsx", b"{}", engine) is None
    for method in ("GET", "PUT", "DELETE", "PATCH"):
        status, body = handle_completions_route(method, "/v1/completions", b"", engine)
        assert status == 405 and body["error"]["code"] == "method_not_allowed"
    body = json.dumps({"prompt": [1], "max_tokens": 8, "temperature": 0})
    for path in ("/v1/completions", "/v1/completions/", "/v1/completions?x=1"):
        for payload in (body, body.encode("utf-8"), json.loads(body)):
            status, out = handle_completions_route("post", path, payload, engine)
            assert status == 200 and out["choices"][0]["text"] == HELLO, (path, type(payload))
    for bad in (b"", "", b"{oops", b"\xff\xfe", b"[1]", b"null"):
        status, out = handle_completions_route("POST", "/v1/completions", bad, engine)
        assert status == 400 and out["error"]["code"] == "invalid_request_error", bad


def test_parse_completion_request_normalizes_fields():
    req = parse_completion_request({"prompt": ["only one"], "stop": "x", "seed": 3, "stream": True,
                                    "stream_options": {"include_usage": True}})
    assert req.prompt == "only one" and req.stop == ("x",) and req.seed == 3 and req.stream and req.include_usage
    assert req.model == "atlas-tiny" and req.max_tokens == 16 and req.temperature == 1.0
    assert parse_completion_request({"prompt": [[1, 2, 3]]}).prompt == [1, 2, 3]
    assert parse_completion_request({"prompt": [1], "stop": ["a", "a", "b"]}).stop == ("a", "b")  # deduped, order kept


def test_existing_chat_and_models_routes_are_unchanged():
    chat = R.chat_completions({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert chat["choices"][0]["message"]["content"] == "Hello from ATLAS." and chat["object"] == "chat.completion"
    sse = list(R.chat_completions({"model": "m", "messages": [], "stream": True}))
    assert sse[-1] == "data: [DONE]\n\n"
    status, body = R.handle_models_route("GET", "/v1/models", [{"id": "m1"}], now=5)
    assert status == 200 and body["data"][0]["id"] == "m1"
    assert R.main() == 0


# --- runner -----------------------------------------------------------------------

def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed: List[str] = []
    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
        except Exception as exc:
            failed.append(name)
            print(f"  [FAIL] {name}: {type(exc).__name__}: {str(exc)[:300]}")
    if "src" in _MODEL:
        _MODEL["src"].close()
    if failed:
        print(f"ATLAS-169 FAIL {len(failed)}/{len(tests)}: {', '.join(failed)}")
        return 1
    print(f"ATLAS-169 PASS: {len(tests)}/{len(tests)} /v1/completions tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
