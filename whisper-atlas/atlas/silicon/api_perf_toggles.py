"""Performance controls for explicitly bound model sessions, plus a real HTTP CLI."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import logging
import math
from pathlib import Path
import random
import sys
import threading
from typing import Any, Callable, Sequence
import urllib.error
import urllib.parse
import urllib.request

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

PERF_PATH = "/v1/atlas/performance"
LOGGER = logging.getLogger(__name__)
ModelFn = Callable[[tuple[int, ...]], Sequence[float]]


@dataclass(frozen=True)
class PerformanceOptions:
    speculative: bool = False
    q8_kv: bool = False
    speculation_len: int = 4


class CacheBusy(RuntimeError):
    """Changing storage format requires explicit retirement of the current context."""


class PerformanceController:
    """Model owners bind this session and use generate/append_kv/gather_kv in their execution path."""

    def __init__(
        self, target: ModelFn, *, draft: ModelFn | None = None,
        num_kv_heads: int, head_dim: int, device: str = "cuda:0", max_kv_tokens: int = 1024,
    ) -> None:
        import torch
        from atlas.silicon.kv_q8_cu import QuantizedKVCacheQ8

        if not callable(target) or (draft is not None and not callable(draft)):
            raise TypeError("target and optional draft must be model probability callables")
        if type(max_kv_tokens) is not int or max_kv_tokens < 1:
            raise ValueError("max_kv_tokens must be positive")
        QuantizedKVCacheQ8(num_kv_heads, head_dim, device)
        self.target, self.draft = target, draft
        self.num_kv_heads, self.head_dim = num_kv_heads, head_dim
        self.device = torch.device(device)
        self.max_kv_tokens = max_kv_tokens
        self.options = PerformanceOptions()
        self._keys: list[Any] = []
        self._values: list[Any] = []
        self._q8 = None
        self._lock = threading.RLock()

    def _tokens(self) -> int:
        return len(self._q8.k_blocks) if self._q8 is not None else len(self._keys)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"object": "atlas.performance", **asdict(self.options), "draft_bound": self.draft is not None,
                    "kv_tokens": self._tokens(), "max_kv_tokens": self.max_kv_tokens,
                    "device": str(self.device),
                    "scope": "bound model session; unbound servers are not silently retrofitted"}

    def update(self, body: Any) -> dict[str, Any]:
        from atlas.silicon.kv_q8_cu import QuantizedKVCacheQ8

        allowed = {"speculative", "q8_kv", "speculation_len", "reset_kv"}
        if not isinstance(body, dict) or not body or set(body) - allowed:
            raise ValueError("provide speculative, q8_kv, speculation_len and/or reset_kv only")
        for key in ("speculative", "q8_kv", "reset_kv"):
            if key in body and not isinstance(body[key], bool):
                raise ValueError(f"{key} must be boolean")
        if "speculation_len" in body and (
                type(body["speculation_len"]) is not int or not 1 <= body["speculation_len"] <= 32):
            raise ValueError("speculation_len must be an integer in 1..32")
        with self._lock:
            gamma = body.get("speculation_len", self.options.speculation_len)
            options = PerformanceOptions(body.get("speculative", self.options.speculative),
                                         body.get("q8_kv", self.options.q8_kv), gamma)
            if options.speculative and self.draft is None:
                raise ValueError("cannot enable speculation without a bound draft model")
            change = options.q8_kv != self.options.q8_kv
            reset = body.get("reset_kv", False)
            if change and self._tokens() and not reset:
                raise CacheBusy("KV format change requires reset_kv=true; active context is preserved")
            new_cache = QuantizedKVCacheQ8(self.num_kv_heads, self.head_dim, self.device) if options.q8_kv else None
            if change or reset:
                self._keys.clear()
                self._values.clear()
                self._q8 = new_cache
            self.options = options
            return self.snapshot()

    def append_kv(self, key, value) -> None:
        import torch

        shape = (self.num_kv_heads, self.head_dim)
        for tensor in (key, value):
            if (not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.requires_grad
                    or not tensor.is_floating_point() or not torch.isfinite(tensor).all().item()):
                raise ValueError("K/V must be finite inference tensors matching the bound geometry")
        with self._lock:
            if self._tokens() >= self.max_kv_tokens:
                raise ValueError("bound KV context capacity reached; explicitly reset before continuing")
            if self._q8 is not None:
                self._q8.append(key, value)
            else:
                stored_key = key.to(self.device, dtype=torch.float32).clone()
                stored_value = value.to(self.device, dtype=torch.float32).clone()
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                self._keys.append(stored_key)
                self._values.append(stored_value)

    def gather_kv(self):
        import torch

        with self._lock:
            if self._q8 is not None:
                return self._q8.gather()
            if not self._keys:
                shape = (0, self.num_kv_heads, self.head_dim)
                return (torch.empty(shape, device=self.device), torch.empty(shape, device=self.device))
            if self.device.type == "cuda":
                stream = torch.cuda.current_stream(self.device)
                for tensor in self._keys + self._values:
                    tensor.record_stream(stream)
            return torch.stack(self._keys), torch.stack(self._values)

    @staticmethod
    def _model(model: ModelFn, context: tuple[int, ...]) -> list[float]:
        probabilities = [float(p) for p in model(context)]
        if (not probabilities or any(not math.isfinite(p) or p < 0 for p in probabilities)
                or not math.isfinite(sum(probabilities)) or sum(probabilities) <= 0):
            raise ValueError("bound model returned an invalid probability distribution")
        total = sum(probabilities)
        return [p / total for p in probabilities]

    def generate(
        self, prompt: Sequence[int], max_new_tokens: int, *, greedy: bool = True,
        seed: int = 0, eos_token_id: int | None = None,
    ):
        from atlas.silicon.speculative import SpecResult, SpecStats, SpeculativeEngine

        if (type(max_new_tokens) is not int or not 0 <= max_new_tokens <= 4096
                or not isinstance(greedy, bool) or type(seed) is not int
                or any(type(token) is not int or token < 0 for token in prompt)):
            raise ValueError("provide integer tokens, bounded token count, boolean greedy and integer seed")
        if eos_token_id is not None and (type(eos_token_id) is not int or eos_token_id < 0):
            raise ValueError("eos_token_id must be a nonnegative integer")
        with self._lock:
            vocabulary_size = None

            def checked(model, context):
                nonlocal vocabulary_size
                probabilities = self._model(model, context)
                if vocabulary_size is None:
                    vocabulary_size = len(probabilities)
                if len(probabilities) != vocabulary_size:
                    raise ValueError("draft and target must keep the same vocabulary size")
                return probabilities

            target = lambda context: checked(self.target, context)
            if self.options.speculative:
                if self.draft is None:
                    raise RuntimeError("draft model binding disappeared")
                draft = lambda context: checked(self.draft, context)
                engine = SpeculativeEngine(draft, target, speculation_len=self.options.speculation_len,
                                           greedy=greedy, seed=seed)
                return engine.generate(prompt, max_new_tokens, eos_token_id)
            context = list(prompt)
            generated = []
            rng = random.Random(seed)
            stats = SpecStats()
            for _ in range(max_new_tokens):
                probabilities = target(tuple(context))
                stats.target_evals += 1
                token = max(range(len(probabilities)), key=probabilities.__getitem__) if greedy else (
                    rng.choices(range(len(probabilities)), weights=probabilities, k=1)[0])
                context.append(token)
                generated.append(token)
                if token == eos_token_id:
                    return SpecResult(generated, "stop", stats)
            return SpecResult(generated, "length", stats)


def handle_performance_route(
    method: str, path: str, body: Any, controller: PerformanceController | None,
) -> tuple[int, dict[str, Any]] | None:
    if path != PERF_PATH:
        return None
    if controller is None:
        return 503, {"error": {"code": "performance_unavailable", "message": "no model session is bound"}}
    try:
        if method == "GET":
            return 200, controller.snapshot()
        if method == "POST":
            return 200, controller.update(body)
    except ValueError as exc:
        return 400, {"error": {"code": "invalid_performance_options", "message": str(exc)}}
    except CacheBusy as exc:
        return 409, {"error": {"code": "kv_context_active", "message": str(exc)}}
    except RuntimeError as exc:
        LOGGER.exception("Bound performance control failed")
        return 503, {"error": {"code": "performance_failed", "message": str(exc)}}
    return 405, {"error": {"code": "method_not_allowed", "message": "use GET or POST"}}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="atlas silicon perf", description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:11435")
    parser.add_argument("--speculative", choices=("on", "off"))
    parser.add_argument("--q8-kv", choices=("on", "off"))
    parser.add_argument("--speculation-len", type=int)
    parser.add_argument("--reset-kv", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        import pytest
        tests = Path(__file__).resolve().parents[2] / "tests" / "silicon" / "test_silicon_119_perf_toggles.py"
        result = pytest.main([str(tests), "-q", "-s", "-p", "no:cacheprovider"])
        if result == pytest.ExitCode.OK:
            print("SILICON_119_PERF_TOGGLES_PASS")
        return int(result)
    parsed = urllib.parse.urlsplit(args.url)
    if (parsed.scheme not in ("http", "https") or not parsed.netloc
            or parsed.username or parsed.fragment or parsed.query):
        parser.error("--url must be an HTTP(S) base URL without credentials, query or fragment")
    if args.speculation_len is not None and not 1 <= args.speculation_len <= 32:
        parser.error("--speculation-len must be in 1..32")
    body = {}
    if args.speculative is not None:
        body["speculative"] = args.speculative == "on"
    if args.q8_kv is not None:
        body["q8_kv"] = args.q8_kv == "on"
    if args.speculation_len is not None:
        body["speculation_len"] = args.speculation_len
    if args.reset_kv:
        body["reset_kv"] = True
    request = urllib.request.Request(args.url.rstrip("/") + PERF_PATH,
                                     data=json.dumps(body).encode() if body else None,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.load(response)
    except urllib.error.HTTPError as exc:
        print(f"atlas silicon perf: HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}",
              file=sys.stderr)
        return 1
    except (urllib.error.URLError, json.JSONDecodeError) as exc:
        print(f"atlas silicon perf: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(data, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
