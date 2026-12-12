"""APEX-162: provider interruption & fallback QA.

Stream-level companion to APEX-010's generate() fallback policy: when a
provider dies mid-stream (exception, stall past the chunk deadline, or a
clean-but-empty stream), consumption restarts on the next eligible
provider with the *same* context, discards the partial output, and
reports exactly which providers were interrupted and why. Privacy gating
(classify_messages + policy) applies to streams exactly as to generate():
private context never reaches an unapproved cloud endpoint, even as a
fallback.
"""
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ChatMessage, GenerationResponse, ProviderCapabilities  # noqa: E402
from apex.providers.fallback import (  # noqa: E402
    FallbackPolicy,
    ProviderEndpoint,
    classify_messages,
)


@dataclass
class StreamResult:
    text: str
    provider: str
    interrupted: list[str] = field(default_factory=list)
    partial_discarded: list[str] = field(default_factory=list)


class StreamExhaustedError(RuntimeError):
    def __init__(self, attempts):
        self.attempts = list(attempts)
        super().__init__("all providers interrupted/exhausted: " + "; ".join(self.attempts))


def stream_with_fallback(endpoints, messages, *, chunk_timeout=5.0, policy=None):
    """Consume a stream with interruption fallback (QA harness under test)."""
    policy = policy or FallbackPolicy()
    data_class = classify_messages(messages)
    attempts: list[str] = []
    interrupted: list[str] = []
    partial: list[str] = []
    for ep in sorted(endpoints, key=lambda e: e.priority):
        if not ep.is_local and not policy.allow_cloud:
            attempts.append(f"{ep.name}: blocked (cloud disabled)")
            continue
        if not ep.is_local and data_class == "private" and ep.name not in policy.cloud_allowlist:
            attempts.append(f"{ep.name}: blocked (privacy)")
            continue
        chunks: list[str] = []
        q: queue.Queue = queue.Queue()

        def produce(ep=ep, q=q):
            try:
                for chunk in ep.provider.stream(ep.model, list(messages)):
                    q.put(("chunk", chunk))
                q.put(("done", None))
            except BaseException as exc:  # noqa: BLE001 - surfaced to consumer
                q.put(("error", exc))

        thread = threading.Thread(target=produce, daemon=True)
        thread.start()
        failure = None
        while True:
            try:
                kind, payload = q.get(timeout=chunk_timeout)
            except queue.Empty:
                failure = f"chunk timeout after {chunk_timeout}s"
                break
            if kind == "chunk":
                chunks.append(str(payload))
            elif kind == "done":
                break
            else:
                failure = f"{type(payload).__name__}: {payload}"
                break
        if failure is None and chunks:
            return StreamResult(text="".join(chunks), provider=ep.name,
                                interrupted=interrupted, partial_discarded=partial)
        if failure is None:
            failure = "empty stream"
        attempts.append(f"{ep.name}: interrupted ({failure})")
        interrupted.append(ep.name)
        if chunks:
            partial.append("".join(chunks))
    raise StreamExhaustedError(attempts)


class ScriptedStreamProvider:
    def __init__(self, name, *, chunks=(), fail_after=None, delay_after=None):
        self.name = name
        self.chunks = list(chunks)
        self.fail_after = fail_after      # raise after N chunks
        self.delay_after = delay_after    # (count, seconds) stall
        self.calls = 0
        self.last_messages = None

    def list_models(self):
        return [{"id": "m"}]

    def capabilities(self, model):
        return ProviderCapabilities()

    def generate(self, model, messages, **kw):
        return GenerationResponse(content="".join(self.chunks), model=model, provider=self.name)

    def stream(self, model, messages, **kw):
        self.calls += 1
        self.last_messages = list(messages)
        for i, chunk in enumerate(self.chunks):
            if self.fail_after is not None and i >= self.fail_after:
                raise RuntimeError(f"{self.name} died mid-stream")
            yield chunk
            if self.delay_after and i == self.delay_after[0]:
                time.sleep(self.delay_after[1])
        if self.fail_after is not None and self.fail_after >= len(self.chunks):
            raise RuntimeError(f"{self.name} died at stream end")


def _ep(name, provider, local=True, priority=100):
    return ProviderEndpoint(name=name, provider=provider, model="m", is_local=local, priority=priority)


MSGS = [ChatMessage("user", "tell me a story")]


def test_mid_stream_crash_falls_back_with_same_context():
    bad = ScriptedStreamProvider("bad", chunks=["partial-", "output"], fail_after=1)
    good = ScriptedStreamProvider("good", chunks=["full ", "answer"])
    result = stream_with_fallback([_ep("bad", bad, priority=1), _ep("good", good, priority=2)], MSGS)
    assert result.provider == "good" and result.text == "full answer"
    assert result.interrupted == ["bad"] and result.partial_discarded == ["partial-"]
    assert good.last_messages is not None
    assert [(m.role, m.content) for m in good.last_messages] == [("user", "tell me a story")]


def test_stall_times_out_and_falls_back():
    slow = ScriptedStreamProvider("slow", chunks=["start", "rest"], delay_after=(0, 2.0))
    good = ScriptedStreamProvider("good", chunks=["fast-answer"])
    result = stream_with_fallback([_ep("slow", slow, priority=1), _ep("good", good, priority=2)],
                                  MSGS, chunk_timeout=0.3)
    assert result.provider == "good" and result.text == "fast-answer"
    assert result.interrupted == ["slow"]


def test_empty_stream_counts_as_interruption():
    empty = ScriptedStreamProvider("empty", chunks=[])
    good = ScriptedStreamProvider("good", chunks=["content"])
    result = stream_with_fallback([_ep("empty", empty, priority=1), _ep("good", good, priority=2)], MSGS)
    assert result.provider == "good" and result.interrupted == ["empty"]


def test_all_interrupted_raises_with_attempt_chain():
    a = ScriptedStreamProvider("a", chunks=["x"], fail_after=0)
    b = ScriptedStreamProvider("b", chunks=["y"], fail_after=0)
    with pytest.raises(StreamExhaustedError) as ei:
        stream_with_fallback([_ep("a", a, priority=1), _ep("b", b, priority=2)], MSGS)
    assert "a:" in str(ei.value) and "b:" in str(ei.value)


def test_private_context_never_streams_to_cloud_fallback():
    local = ScriptedStreamProvider("local", chunks=["x"], fail_after=0)
    cloud = ScriptedStreamProvider("cloud", chunks=["leaked"])
    secret_msgs = [ChatMessage("user", "my password: hunter2, summarize it")]
    with pytest.raises(StreamExhaustedError):
        stream_with_fallback([_ep("local", local, True, 1), _ep("cloud", cloud, False, 2)],
                             secret_msgs)
    assert cloud.calls == 0


def test_healthy_first_provider_no_fallback():
    good = ScriptedStreamProvider("good", chunks=["a", "b", "c"])
    backup = ScriptedStreamProvider("backup", chunks=["z"])
    result = stream_with_fallback([_ep("good", good, priority=1), _ep("backup", backup, priority=2)], MSGS)
    assert result.text == "abc" and result.interrupted == [] and backup.calls == 0


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: mid-stream crashes/stalls/empty streams fall back losslessly-by-restart; privacy gate holds")
        print("APEX-162 PASS: provider interruption & fallback QA")
    raise SystemExit(rc)
