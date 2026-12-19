"""Deterministic offline mock AI provider for CI and unit tests (WHISP-361).

Tests must never call a real model: it is slow, costs money and answers
differently every time.  This provider answers purely from a hash of the
request, so the same prompt and options always produce byte-identical output
on every machine and every run, while different prompts still differ.

Interface
---------
The object is deliberately small and duck-typed so it drops into the existing
runtime without a framework:

* :meth:`MockProvider.complete` -- ``complete(prompt, **options) -> str``
* :meth:`MockProvider.handler` -- ``(prompt, options) -> str``, the exact
  callable :class:`whisper_lang.ai.ask_runtime.AskRuntime` expects
* :meth:`MockProvider.stream` -- ``Iterator[str]`` of chunks that concatenate
  to the same text as :meth:`complete`
* :meth:`MockProvider.config` -- a ``ProviderConfig`` named ``mock`` for
  :class:`whisper_lang.ai.provider_router.ProviderRouter`

Deterministic behaviours
------------------------
``json``/``schema`` options
    Returns JSON with exactly the requested keys and the requested primitive
    types, generated from the request hash.
``labels`` option
    Picks one of the supplied labels, stable for a given prompt.
``script``
    Exact ``prompt -> response`` overrides (str or callable) take precedence
    over generation, so a test can pin any answer it likes.
``fail_next``
    Injects one exception to exercise error paths.

Every call is recorded in :attr:`MockProvider.calls` with its prompt, options
and response, so tests can assert what the code under test actually sent.

Example
-------
>>> provider = MockProvider()
>>> provider.complete("hello") == provider.complete("hello")
True
>>> provider.complete("hello") != provider.complete("other")
True
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

__all__ = [
    "PASS_TOKEN",
    "MockProviderError",
    "MockCall",
    "MockProvider",
    "mock_provider",
]

PASS_TOKEN = "WHISP-361 PASS"
DEFAULT_MODEL = "mock-1"

_WORDS = (
    "amber", "basalt", "cobalt", "dune", "ember", "fjord", "granite", "harbor",
    "indigo", "juniper", "kelp", "lumen", "meadow", "nimbus", "onyx", "prairie",
    "quartz", "ridge", "sable", "tundra", "umber", "valley", "willow", "zephyr",
)
_VERBS = (
    "summarises", "traces", "explains", "checks", "measures", "sketches",
    "ranks", "validates", "describes", "outlines",
)
_NOUNS = (
    "the request", "the payload", "the sentence", "the record", "the sample",
    "the document", "the list", "the table",
)


class MockProviderError(RuntimeError):
    """Raised by a mock provider that was told to fail."""


@dataclass(frozen=True)
class MockCall:
    """One recorded request/response pair."""

    prompt: str
    options: Mapping[str, Any]
    response: str
    model: str

    def matches(self, prompt: str, **options: Any) -> bool:
        if self.prompt != prompt:
            return False
        return all(self.options.get(k) == v for k, v in options.items())


@dataclass
class _Script:
    exact: Dict[str, Any] = field(default_factory=dict)
    matchers: List[Any] = field(default_factory=list)


class MockProvider:
    """Offline, hash-deterministic stand-in for a real model provider.

    Parameters
    ----------
    seed:
        Salt mixed into the hash.  Two providers with different seeds answer
        differently, which lets tests prove output really is derived and not
        hard-coded.
    model:
        Model name reported in calls and in the provider config.
    latency:
        Optional artificial delay per call, in seconds, for timeout tests.
    script:
        ``{prompt: response}`` or a list of ``(predicate, response)`` pairs,
        where ``response`` may be a string or a callable taking the options.
    cache:
        Optional cache object exposing ``get(key)``/``put(key, value)`` such as
        :class:`whisper_lang.ai.ai_cache.AiCache`; repeated requests reuse the
        stored answer and are still recorded.
    """

    name = "mock"

    def __init__(
        self,
        seed: str = "whisper-mock",
        *,
        model: str = DEFAULT_MODEL,
        latency: float = 0.0,
        script: Optional[Mapping[str, Any] | Sequence[Any]] = None,
        cache: Any = None,
    ) -> None:
        if latency < 0:
            raise ValueError("latency must be >= 0")
        self.seed = seed
        self.model = model
        self.latency = float(latency)
        self.cache = cache
        self.calls: List[MockCall] = []
        self._script = _Script()
        self._lock = threading.Lock()
        self._failures: List[BaseException] = []
        if script:
            self.set_script(script)

    # -- scripting ---------------------------------------------------------
    def set_script(self, script: Mapping[str, Any] | Sequence[Any]) -> None:
        """Install exact-match or predicate-based responses."""
        if isinstance(script, Mapping):
            self._script.exact.update(script)
            return
        for entry in script:
            try:
                predicate, response = entry
            except (TypeError, ValueError) as exc:
                raise ValueError("script entries must be (predicate, response)") from exc
            if not callable(predicate):
                raise TypeError("script predicate must be callable")
            self._script.matchers.append((predicate, response))

    def fail_next(self, error: Optional[BaseException] = None, times: int = 1) -> None:
        """Queue ``times`` failures to be raised by upcoming calls."""
        if times < 1:
            raise ValueError("times must be >= 1")
        with self._lock:
            for _ in range(times):
                self._failures.append(error or MockProviderError("mock provider failure"))

    def reset(self) -> None:
        """Forget recorded calls and queued failures (keeps the script)."""
        with self._lock:
            self.calls.clear()
            self._failures.clear()

    # -- generation --------------------------------------------------------
    def _digest(self, prompt: str, options: Mapping[str, Any]) -> str:
        payload = json.dumps(
            {"seed": self.seed, "model": self.model, "prompt": prompt,
             "options": {k: v for k, v in options.items() if k != "cache"}},
            sort_keys=True,
            default=repr,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _pick(seq: Sequence[str], digest: str, offset: int) -> str:
        return seq[int(digest[offset:offset + 4], 16) % len(seq)]

    def _generate_json(self, digest: str, schema: Mapping[str, Any]) -> str:
        data: Dict[str, Any] = {}
        properties = schema.get("properties") if isinstance(schema, Mapping) else None
        if not isinstance(properties, Mapping):
            properties = {str(k): {"type": "string"} for k in (schema or {})}
        for index, (key, spec) in enumerate(sorted(properties.items())):
            kind = (spec or {}).get("type", "string") if isinstance(spec, Mapping) else spec
            slot = digest[(index * 4) % 60:(index * 4) % 60 + 4] or "0000"
            number = int(slot, 16)
            if kind in ("integer", "number"):
                data[key] = number % 100
            elif kind == "boolean":
                data[key] = bool(number % 2)
            elif kind == "array":
                item = self._pick(_WORDS, digest, (index * 4 + 8) % 60)
                data[key] = [item, self._pick(_WORDS, digest, (index * 4 + 12) % 60)]
            elif kind == "object":
                data[key] = {"value": self._pick(_NOUNS, digest, (index * 4 + 4) % 60)}
            elif kind == "null":
                data[key] = None
            else:
                data[key] = self._pick(_WORDS, digest, (index * 4 + 4) % 60)
        return json.dumps(data, sort_keys=True, ensure_ascii=False)

    def _generate_text(self, digest: str, prompt: str) -> str:
        verb = self._pick(_VERBS, digest, 0)
        noun = self._pick(_NOUNS, digest, 4)
        adjective = self._pick(_WORDS, digest, 8)
        topic = re.sub(r"\s+", " ", prompt).strip()[:60]
        if topic:
            return f"The {adjective} mock {verb} {noun} about \"{topic}\"."
        return f"The {adjective} mock {verb} {noun}."

    def _scripted(self, prompt: str, options: Mapping[str, Any]) -> Optional[str]:
        if prompt in self._script.exact:
            value = self._script.exact[prompt]
            return str(value(options)) if callable(value) else str(value)
        for predicate, value in self._script.matchers:
            if predicate(prompt):
                return str(value(options)) if callable(value) else str(value)
        return None

    def _answer(self, prompt: str, options: Mapping[str, Any]) -> str:
        scripted = self._scripted(prompt, options)
        if scripted is not None:
            return scripted
        digest = self._digest(prompt, options)
        labels = options.get("labels")
        if labels is not None:
            if not isinstance(labels, (list, tuple)) or not labels:
                raise ValueError("labels must be a non-empty sequence")
            return str(labels[int(digest[:4], 16) % len(labels)])
        schema = options.get("schema") or options.get("response_format")
        if isinstance(schema, Mapping):
            if schema.get("type") == "object" or "properties" in schema:
                return self._generate_json(digest, schema)
            return self._generate_json(digest, {"value": schema})
        if isinstance(schema, (list, tuple)):
            return self._generate_json(digest, {"type": "object",
                                                "properties": {str(k): {"type": "string"}
                                                               for k in schema}})
        if options.get("json"):
            keys = options.get("keys") or ["answer"]
            return self._generate_json(
                digest, {"type": "object", "properties": {str(k): {"type": "string"}
                                                         for k in keys}}
            )
        return self._generate_text(digest, prompt)

    # -- public API --------------------------------------------------------
    def complete(self, prompt: str, **options: Any) -> str:
        """Return a deterministic completion for ``prompt``."""
        if not isinstance(prompt, str):
            raise TypeError("prompt must be str")
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        with self._lock:
            if self._failures:
                raise self._failures.pop(0)
        if self.latency:
            import time

            time.sleep(self.latency)

        key = None
        if self.cache is not None:
            key = self.cache.key(prompt, model=self.model, provider=self.name,
                                 **options)
            cached = self.cache.get(key)
            if cached is not None:
                with self._lock:
                    self.calls.append(MockCall(prompt, dict(options), str(cached), self.model))
                return str(cached)

        response = self._answer(prompt, options)
        if self.cache is not None and key is not None:
            self.cache.put(key, response)
        with self._lock:
            self.calls.append(MockCall(prompt, dict(options), response, self.model))
        return response

    def handler(self, prompt: str, options: Optional[Mapping[str, Any]] = None) -> str:
        """``AskRuntime`` compatible handler."""
        return self.complete(prompt, **dict(options or {}))

    def stream(self, prompt: str, *, chunk_size: int = 8, **options: Any) -> Iterator[str]:
        """Yield the completion in fixed-size chunks."""
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        text = self.complete(prompt, **options)
        for start in range(0, len(text), chunk_size):
            yield text[start:start + chunk_size]

    def config(self) -> Any:
        """A ``ProviderConfig`` for ``ProviderRouter`` (imported lazily)."""
        from whisper_lang.ai.provider_router import ProviderConfig

        return ProviderConfig(self.name, "mock://offline", self.model, "mock")

    def register(self, router: Any) -> Any:
        """Register this provider on a ``ProviderRouter`` and return the router."""
        router.register(self.config())
        return router

    # -- introspection -----------------------------------------------------
    @property
    def calls_made(self) -> int:
        return len(self.calls)

    @property
    def last_call(self) -> Optional[MockCall]:
        return self.calls[-1] if self.calls else None

    def prompts(self) -> List[str]:
        return [call.prompt for call in self.calls]

    def responses(self) -> List[str]:
        return [call.response for call in self.calls]

    def __call__(self, prompt: str, options: Optional[Mapping[str, Any]] = None) -> str:
        return self.handler(prompt, options)


def mock_provider(seed: str = "whisper-mock", **kwargs: Any) -> MockProvider:
    """Convenience constructor, mirroring the other ``*_provider`` factories."""
    return MockProvider(seed, **kwargs)


def replay(entries: Iterable[str], provider: Optional[MockProvider] = None) -> MockProvider:
    """Seed a provider so each prompt replays a fixed answer, in order."""
    store = provider or MockProvider()
    store.set_script({prompt: response for prompt, response in
                      _pair_up(list(entries))})
    return store


def _pair_up(items: List[str]) -> List[tuple]:
    if len(items) % 2:
        raise ValueError("replay needs an even number of prompt/response entries")
    return [(items[i], items[i + 1]) for i in range(0, len(items), 2)]


def main(argv: Optional[List[str]] = None) -> int:
    """Demo: determinism, schema mode, labels, streaming and call log."""
    provider = MockProvider()
    first = provider.complete("Summarise the ledger")
    second = provider.complete("Summarise the ledger")
    print("deterministic:", first == second)
    print("sample:", first)
    print("differs across prompts:",
          first != provider.complete("Classify the receipt"))

    schema = {"type": "object",
              "properties": {"title": {"type": "string"},
                             "score": {"type": "integer"},
                             "flagged": {"type": "boolean"}}}
    payload = provider.complete("rate this", schema=schema)
    print("schema payload:", payload)
    decoded = json.loads(payload)
    assert set(decoded) == {"title", "score", "flagged"}
    assert isinstance(decoded["score"], int) and isinstance(decoded["flagged"], bool)

    label = provider.complete("tone?", labels=["positive", "negative", "neutral"])
    print("label:", label)
    assert label in {"positive", "negative", "neutral"}

    streamed = "".join(provider.stream("stream me", chunk_size=5))
    print("stream matches complete:", streamed == provider.complete("stream me"))

    provider.fail_next()
    try:
        provider.complete("boom")
    except MockProviderError as exc:
        print("injected failure:", exc)

    print("calls recorded:", provider.calls_made)
    print("last prompt:", provider.last_call.prompt)
    assert provider.complete("Summarise the ledger") == first
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
