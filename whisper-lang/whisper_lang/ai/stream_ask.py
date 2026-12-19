"""WHISP-343: First-class `stream "prompt"` live token iterator.

Provides a streaming iterator over AI response tokens, compatible with
the AskRuntime provider interface.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, Optional


@dataclass(frozen=True)
class StreamChunk:
    """A single token chunk from a streaming response."""
    token: str
    done: bool
    model: str
    error: Optional[str] = None


class StreamAskRuntime:
    """Evaluates `stream "prompt"` expressions yielding live token iterators."""

    def __init__(
        self,
        handler: Optional[Callable[[str, Dict[str, Any]], Iterator[str]]] = None,
        endpoint: Optional[str] = None,
        model: str = "whisper-default",
    ) -> None:
        self.handler = handler
        self.endpoint = endpoint
        self.model = model

    def stream(self, prompt: str, **options: Any) -> Iterator[StreamChunk]:
        """Yield live tokens from the AI provider."""
        if not isinstance(prompt, str) or not prompt.strip():
            yield StreamChunk(token="", done=True, model=self.model, error="Empty prompt")
            return

        # Local handler streaming
        if self.handler is not None:
            try:
                for token in self.handler(prompt, {}):
                    yield StreamChunk(token=token, done=False, model=self.model)
                yield StreamChunk(token="", done=True, model=self.model)
                return
            except Exception as exc:
                yield StreamChunk(token="", done=True, model=self.model, error=str(exc))
                return

        # HTTP streaming endpoint
        if self.endpoint:
            payload = json.dumps({"prompt": prompt, "model": self.model, "stream": True}).encode("utf-8")
            req = urllib.request.Request(
                self.endpoint,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8").strip()
                        if not line:
                            continue
                        if line.startswith("data: "):
                            data = line[6:].strip()
                            if data == "[DONE]":
                                yield StreamChunk(token="", done=True, model=self.model)
                                return
                            try:
                                event = json.loads(data)
                                token = event.get("choices", [{}])[0].get("delta", {}).get("content", "")
                                if token:
                                    yield StreamChunk(token=token, done=False, model=self.model)
                            except json.JSONDecodeError:
                                continue
                    yield StreamChunk(token="", done=True, model=self.model)
                    return
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                yield StreamChunk(token="", done=True, model=self.model, error=str(exc))
                return

        yield StreamChunk(token="", done=True, model=self.model, error="No AI provider configured")


def main() -> int:
    """Self-test with a mock streaming handler."""
    def mock_handler(prompt: str, options: dict) -> Iterator[str]:
        for word in "Hello world from stream".split():
            yield word + " "

    runtime = StreamAskRuntime(handler=mock_handler)
    chunks = list(runtime.stream("test prompt"))
    assert len(chunks) == 6  # 5 tokens + final done
    assert chunks[0].token == "Hello "
    assert chunks[1].token == "world "
    assert chunks[2].token == "from "
    assert chunks[3].token == "stream"
    assert chunks[4].done is True
    assert chunks[4].model == "whisper-default"
    print("WHISP-343 STREAM ASK PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
