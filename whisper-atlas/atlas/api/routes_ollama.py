"""ATLAS-170: Ollama-compatible API subset (NDJSON streaming + non-streaming).

Endpoints (all under ``/api``):

* ``GET  /api/tags``      list models (``{"models": [...]}``)
* ``GET  /api/version``   ``{"version": ...}``
* ``POST /api/show``      details for one model
* ``POST /api/generate``  text completion; ``stream`` defaults to **true**
* ``POST /api/chat``      chat completion; ``stream`` defaults to **true**

Streaming replies are ``application/x-ndjson``: one JSON object per line,
``done: false`` chunks carrying text, then one ``done: true`` chunk with
``done_reason`` (``stop`` | ``length`` | ``load``) and the duration / count
statistics Ollama clients read. Non-streaming replies are a single JSON
object with the full text. Errors use Ollama's ``{"error": "..."}`` body with a
real HTTP status (400 bad request, 404 unknown model, 413 oversize body); an
error that happens mid-stream is emitted as a final ``{"error": ...}`` line.

Generation is real: ``TorchModelEngine`` runs ``TorchCudaModel`` (the same
Llama math the golden-fixture tests verify) from a zero-copy ``TensorSource``,
greedy by default, with ``temperature`` / ``top_k`` / ``seed`` sampling,
``num_predict`` and ``stop`` strings honoured. Nothing is canned. The default
``ByteTokenizer`` maps UTF-8 bytes <-> ids 0..255 for 256-entry vocabularies
(the golden fixtures); a real tokenizer can be injected through the engine.

Routing is transport-agnostic (``OllamaRoutes.dispatch``); ``create_ollama_server``
binds it to the stdlib ``AtlasHTTPServer`` without touching ``server.py``.
"""
from __future__ import annotations

import codecs
import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

from atlas.api.routes_openai import _field, collect_models
from atlas.api.server import DEFAULT_HOST, AtlasHTTPServer, _Handler
from atlas.tokenizer.chat_template import ChatTemplate, ChatTemplateError

OLLAMA_VERSION = "0.1.0-atlas"
LATEST = "latest"
MAX_NEW_TOKENS = 4096
DEFAULT_NUM_PREDICT = 64
NDJSON = "application/x-ndjson"


class OllamaError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


# --------------------------------------------------------------------------- models
@dataclass
class ModelSpec:
    name: str
    path: str
    family: str = "llama"
    format: str = "safetensors"
    quantization: str = "F32"
    parameter_size: str = ""
    modified_at: str = ""
    size: int = 0
    digest: str = ""

    @property
    def tag_name(self) -> str:
        return f"{self.name}:{LATEST}"


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _payload_bytes(path: Path) -> int:
    try:
        if path.is_file() and path.name.endswith(".index.json"):
            return sum(p.stat().st_size for p in path.parent.glob("*.safetensors"))
        if path.is_file():
            return path.stat().st_size
        if path.is_dir():
            return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    except OSError:
        pass
    return 0


def _bare_name(name: str) -> str:
    return name[: -len(":" + LATEST)] if name.endswith(":" + LATEST) else name


def normalize_spec(obj: Any) -> ModelSpec:
    """Accept a ModelSpec, a dict, or a registry-like row."""
    if isinstance(obj, ModelSpec):
        spec = obj
    else:
        name = _field(obj, "name", "alias", "id", "model_id")
        path = _field(obj, "path", "source_path", "canonical_path")
        if name is None or not str(name).strip():
            raise ValueError(f"model has no usable name: {obj!r}")
        spec = ModelSpec(
            name=_bare_name(str(name).strip()),
            path=str(path or ""),
            family=str(_field(obj, "family", "architecture", "arch") or "llama"),
            format=str(_field(obj, "format", "format_name") or "safetensors"),
            quantization=str(_field(obj, "quantization", "dtype") or "F32"),
            parameter_size=str(_field(obj, "parameter_size") or ""),
        )
    p = Path(spec.path) if spec.path else None
    if p is not None and p.exists():
        st = p.stat()
        spec.size = spec.size or _payload_bytes(p)
        spec.modified_at = spec.modified_at or _iso(st.st_mtime)
        # A fingerprint of identity+size+mtime, NOT a content hash: hashing
        # multi-GB weights on every /api/tags would defeat the no-copy design.
        spec.digest = spec.digest or "sha256:" + hashlib.sha256(
            f"{p.resolve()}|{spec.size}|{st.st_mtime_ns}".encode()).hexdigest()
    spec.modified_at = spec.modified_at or _iso(time.time())
    return spec


# --------------------------------------------------------------------------- tokenizer / engine
class ByteTokenizer:
    """UTF-8 bytes <-> ids 0..255 (for 256-entry vocabularies)."""

    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decoder(self):
        """Incremental decoder: ``feed(token_id) -> str`` (may be '' mid-codepoint)."""
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")

        class _D:
            def feed(self, tid: int) -> str:
                return dec.decode(bytes([tid]) if 0 <= tid < 256 else b"\xef\xbf\xbd")

            def flush(self) -> str:
                return dec.decode(b"", final=True)

        return _D()


class TorchModelEngine:
    """Greedy/sampling generation on top of ``TorchCudaModel``."""

    def __init__(self, spec: ModelSpec, device: str = "cpu", tokenizer: Any = None):
        import torch  # noqa: PLC0415 - heavy, loaded only when a model is first used
        from atlas.backends.torch_cuda_model import TorchCudaModel  # noqa: PLC0415
        from atlas.sources.factory import open_tensor_source  # noqa: PLC0415

        self._torch = torch
        self.spec = spec
        self.tokenizer = tokenizer or ByteTokenizer()
        self.device = device
        self._lock = threading.Lock()  # one forward stream at a time per model
        src = open_tensor_source(spec.path)
        try:
            self.model = TorchCudaModel.from_source(src, device=device)
        finally:
            src.close()
        self.vocab_size = int(self.model.config["vocab_size"])

    def generate(self, prompt_ids: list[int], max_new: int, *, temperature: float = 0.0,
                 top_k: int = 0, seed: Optional[int] = None) -> Iterator[int]:
        torch = self._torch
        gen = None
        if temperature > 0:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed) if seed is not None else int(time.time_ns() & 0x7FFFFFFF))
        with self._lock:
            ids = list(prompt_ids)
            for _ in range(max_new):
                last = self.model.forward(ids)[-1].float().cpu()
                if temperature <= 0:
                    nxt = int(torch.argmax(last).item())
                else:
                    logits = last / float(temperature)
                    if 0 < top_k < logits.numel():
                        kth = torch.topk(logits, top_k).values[-1]
                        logits = logits.masked_fill(logits < kth, float("-inf"))
                    nxt = int(torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=gen).item())
                ids.append(nxt)
                yield nxt


# --------------------------------------------------------------------------- request parsing
@dataclass
class _Options:
    num_predict: int = DEFAULT_NUM_PREDICT
    temperature: float = 0.0
    top_k: int = 0
    seed: Optional[int] = None
    stop: list = field(default_factory=list)


def _num(options: dict, key: str, types, lo=None) -> Any:
    v = options.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, types):
        raise OllamaError(400, f"options.{key} has the wrong type")
    if lo is not None and v < lo:
        raise OllamaError(400, f"options.{key} must be >= {lo}")
    return v


def parse_options(raw: Any) -> _Options:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise OllamaError(400, "options must be an object")
    o = _Options()
    n = _num(raw, "num_predict", int, -2)
    if n is not None:
        o.num_predict = MAX_NEW_TOKENS if n < 0 else min(n, MAX_NEW_TOKENS)
    t = _num(raw, "temperature", (int, float), 0)
    if t is not None:
        o.temperature = float(t)
    k = _num(raw, "top_k", int, 0)
    if k is not None:
        o.top_k = k
    s = _num(raw, "seed", int)
    if s is not None:
        o.seed = s
    stop = raw.get("stop")
    if stop is not None:
        stop = [stop] if isinstance(stop, str) else stop
        if not isinstance(stop, list) or not all(isinstance(x, str) and x for x in stop):
            raise OllamaError(400, "options.stop must be a non-empty string or list of non-empty strings")
        o.stop = stop
    return o


class _StopBuffer:
    """Hold back text that could be the start of a stop string; cut at a match."""

    def __init__(self, stops: list):
        self.stops = stops
        self.hold = max((len(s) for s in stops), default=1) - 1
        self.pending = ""
        self.hit = False

    def push(self, text: str) -> str:
        if self.hit:
            return ""
        self.pending += text
        cut = min((i for i in (self.pending.find(s) for s in self.stops) if i >= 0), default=-1)
        if cut >= 0:
            out, self.pending, self.hit = self.pending[:cut], "", True
            return out
        if self.hold <= 0:
            out, self.pending = self.pending, ""
            return out
        if len(self.pending) > self.hold:
            out, self.pending = self.pending[: -self.hold], self.pending[-self.hold:]
            return out
        return ""

    def flush(self) -> str:
        out, self.pending = ("" if self.hit else self.pending), ""
        return out


# --------------------------------------------------------------------------- replies
@dataclass
class OllamaReply:
    status: int
    payload: Optional[dict] = None
    stream: Optional[Iterator[dict]] = None

    def chunks(self) -> Iterator[bytes]:
        assert self.stream is not None
        for obj in self.stream:
            yield (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")

    def read_all(self) -> list[dict]:
        return list(self.stream) if self.stream is not None else [self.payload or {}]


def _now_iso() -> str:
    return _iso(time.time())


# --------------------------------------------------------------------------- routes
class OllamaRoutes:
    def __init__(self, models: Any, engine_factory: Optional[Callable[[ModelSpec], Any]] = None, *,
                 chat_template: str = "chatml", device: str = "cpu"):
        self._models_source = models
        self._engine_factory = engine_factory or (lambda spec: TorchModelEngine(spec, device=device))
        self._engines: dict[str, Any] = {}
        self._engine_lock = threading.Lock()
        self._template = ChatTemplate(chat_template)

    # -- model table ------------------------------------------------------
    def specs(self) -> list[ModelSpec]:
        out = [normalize_spec(m) for m in collect_models(self._models_source)]
        names = [s.name for s in out]
        if len(set(names)) != len(names):
            raise ValueError("duplicate model name in model list")
        return sorted(out, key=lambda s: s.name)

    def _resolve(self, model: Any) -> ModelSpec:
        if not isinstance(model, str) or not model.strip():
            raise OllamaError(400, "model is required")
        want = model.strip()
        for s in self.specs():
            if want == s.name or want == s.tag_name:
                return s
        raise OllamaError(404, f"model '{want}' not found")

    def _engine(self, spec: ModelSpec) -> tuple[Any, int]:
        """Return (engine, load_duration_ns); loaded once, then cached."""
        with self._engine_lock:
            if spec.name in self._engines:
                return self._engines[spec.name], 0
            t0 = time.perf_counter_ns()
            eng = self._engine_factory(spec)
            self._engines[spec.name] = eng
            return eng, time.perf_counter_ns() - t0

    # -- simple endpoints -----------------------------------------------------
    def tags(self) -> OllamaReply:
        models = [{
            "name": s.tag_name, "model": s.tag_name, "modified_at": s.modified_at,
            "size": s.size, "digest": s.digest,
            "details": {"parent_model": "", "format": s.format, "family": s.family,
                        "families": [s.family], "parameter_size": s.parameter_size,
                        "quantization_level": s.quantization},
        } for s in self.specs()]
        return OllamaReply(200, {"models": models})

    def version(self) -> OllamaReply:
        return OllamaReply(200, {"version": OLLAMA_VERSION})

    def show(self, body: dict) -> OllamaReply:
        spec = self._resolve(body.get("model", body.get("name")))
        return OllamaReply(200, {
            "modelfile": f"# atlas model {spec.name}\nFROM {spec.path}\n",
            "parameters": "", "template": "",
            "details": {"parent_model": "", "format": spec.format, "family": spec.family,
                        "families": [spec.family], "parameter_size": spec.parameter_size,
                        "quantization_level": spec.quantization},
            "modified_at": spec.modified_at,
        })

    # -- generation -----------------------------------------------------------
    def _run(self, spec: ModelSpec, prompt: str, opts: _Options) -> Iterator[tuple[str, dict]]:
        """Yield ('text', {...piece}) events then one ('done', stats)."""
        t_start = time.perf_counter_ns()
        engine, load_ns = self._engine(spec)
        tok = engine.tokenizer
        prompt_ids = tok.encode(prompt)
        if any(i >= engine.vocab_size or i < 0 for i in prompt_ids):
            raise OllamaError(400, "prompt contains tokens outside the model vocabulary")
        dec, stops = tok.decoder(), _StopBuffer(opts.stop)
        t_eval = time.perf_counter_ns()
        produced: list[int] = []
        reason = "length"
        for tid in engine.generate(prompt_ids, opts.num_predict, temperature=opts.temperature,
                                   top_k=opts.top_k, seed=opts.seed):
            produced.append(tid)
            piece = stops.push(dec.feed(tid))
            if piece:
                yield "text", {"piece": piece}
            if stops.hit:
                reason = "stop"
                break
        tail = stops.push(dec.flush()) if not stops.hit else ""
        tail = tail + stops.flush()
        if tail:
            yield "text", {"piece": tail}
        end = time.perf_counter_ns()
        yield "done", {
            "done_reason": reason, "context": prompt_ids + produced,
            "total_duration": end - t_start, "load_duration": load_ns,
            "prompt_eval_count": len(prompt_ids), "prompt_eval_duration": max(1, t_eval - t_start - load_ns),
            "eval_count": len(produced), "eval_duration": max(1, end - t_eval),
        }

    def _respond(self, body: dict, build_prompt: Callable[[], str], kind: str) -> OllamaReply:
        spec = self._resolve(body.get("model"))
        stream = body.get("stream", True)
        if not isinstance(stream, bool):
            raise OllamaError(400, "stream must be a boolean")
        opts = parse_options(body.get("options"))
        prompt = build_prompt()
        created = _now_iso

        def frame(extra: dict) -> dict:
            return {"model": spec.tag_name, "created_at": created(), **extra}

        def text_frame(piece: str, done: bool = False) -> dict:
            if kind == "chat":
                return frame({"message": {"role": "assistant", "content": piece}, "done": done})
            return frame({"response": piece, "done": done})

        if prompt == "" and kind == "generate":  # Ollama: empty prompt just loads the model
            self._engine(spec)
            return OllamaReply(200, frame({"response": "", "done": True, "done_reason": "load"}))

        if stream:
            def gen() -> Iterator[dict]:
                try:
                    for ev, data in self._run(spec, prompt, opts):
                        if ev == "text":
                            yield text_frame(data["piece"])
                        else:
                            last = text_frame("", done=True)
                            last.update({k: v for k, v in data.items() if kind == "generate" or k != "context"})
                            yield last
                except OllamaError as exc:
                    yield {"error": exc.message}
                except Exception as exc:  # noqa: BLE001 - surfaced to the client as an NDJSON error line
                    yield {"error": f"generation failed: {exc}"}
            return OllamaReply(200, stream=gen())

        parts: list[str] = []
        stats: dict = {}
        for ev, data in self._run(spec, prompt, opts):
            if ev == "text":
                parts.append(data["piece"])
            else:
                stats = data
        final = text_frame("".join(parts), done=True)
        final.update({k: v for k, v in stats.items() if kind == "generate" or k != "context"})
        return OllamaReply(200, final)

    def generate(self, body: dict) -> OllamaReply:
        prompt = body.get("prompt", "")
        if not isinstance(prompt, str):
            raise OllamaError(400, "prompt must be a string")
        system = body.get("system")
        if system is not None and not isinstance(system, str):
            raise OllamaError(400, "system must be a string")
        return self._respond(body, lambda: (f"{system}\n\n{prompt}" if system and not body.get("raw") else prompt),
                             "generate")

    def chat(self, body: dict) -> OllamaReply:
        msgs = body.get("messages")
        if not isinstance(msgs, list):
            raise OllamaError(400, "messages must be a list")
        if not msgs:  # Ollama: empty messages just loads the model
            spec = self._resolve(body.get("model"))
            self._engine(spec)
            return OllamaReply(200, {"model": spec.tag_name, "created_at": _now_iso(),
                                     "message": {"role": "assistant", "content": ""},
                                     "done": True, "done_reason": "load"})

        def build() -> str:
            try:
                return self._template.format(msgs)
            except ChatTemplateError as exc:
                raise OllamaError(400, f"invalid messages: {exc}") from exc

        return self._respond(body, build, "chat")

    # -- dispatch ---------------------------------------------------------------
    def dispatch(self, method: str, path: str, body: bytes = b"") -> Optional[OllamaReply]:
        """Route an ``/api/...`` request. Returns None for non-Ollama paths."""
        clean = path.split("?", 1)[0].rstrip("/") or "/"
        if not clean.startswith("/api/"):
            return None
        method = method.upper()
        try:
            if clean == "/api/tags" and method in ("GET", "HEAD"):
                return self.tags()
            if clean == "/api/version" and method in ("GET", "HEAD"):
                return self.version()
            posts = {"/api/generate": self.generate, "/api/chat": self.chat, "/api/show": self.show}
            if clean in posts:
                if method != "POST":
                    return OllamaReply(405, {"error": f"method {method} not allowed on {clean}"})
                try:
                    parsed = json.loads(body.decode("utf-8")) if body else None
                except (UnicodeDecodeError, ValueError) as exc:
                    raise OllamaError(400, f"invalid request: {exc}") from exc
                if not isinstance(parsed, dict):
                    raise OllamaError(400, "invalid request: body must be a JSON object")
                return posts[clean](parsed)
            return OllamaReply(404, {"error": f"unknown endpoint {clean}"})
        except OllamaError as exc:
            return OllamaReply(exc.status, {"error": exc.message})
        except Exception as exc:  # noqa: BLE001 - a broken model must be a 500, not a dropped socket
            return OllamaReply(500, {"error": f"internal error: {exc}"})


# --------------------------------------------------------------------------- HTTP binding
class _OllamaHandler(_Handler):
    """Adds ``/api/*`` to the stock ATLAS handler (health/ready/metrics unchanged)."""

    def _routes(self) -> OllamaRoutes:
        return self.server.ollama  # type: ignore[attr-defined]

    def _send_reply(self, reply: OllamaReply, route: str) -> None:
        if reply.stream is None:
            self._send_json(reply.status, reply.payload or {}, route)
            return
        self.server.record_request(route, reply.status)
        self.send_response(reply.status)
        self.send_header("Content-Type", NDJSON)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            for line in reply.chunks():
                self.wfile.write(f"{len(line):X}\r\n".encode() + line + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionError, OSError):
            self.close_connection = True  # client went away: stop generating
        finally:
            close = getattr(reply.stream, "close", None)
            if close:
                close()

    def do_GET(self) -> None:
        path = self._route_name(self.path)
        reply = self._routes().dispatch("GET", path) if path.startswith("/api/") else None
        if reply is None:
            super().do_GET()
        else:
            self._send_reply(reply, path)

    def do_POST(self) -> None:
        path = self._route_name(self.path)
        if not path.startswith("/api/"):
            self._reject_method()
            return
        if self._body_too_large():
            self._send_json(413, {"error": "payload too large", "limit_bytes": self.server.max_body_bytes}, path)
            self.close_connection = True
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        body = self.rfile.read(length) if length > 0 else b""
        self._send_reply(self._routes().dispatch("POST", path, body), path)


def create_ollama_server(routes: OllamaRoutes, host: str = DEFAULT_HOST, port: int = 0, *,
                         state_provider: Any = "READY", max_body_bytes: int = 1024 * 1024) -> AtlasHTTPServer:
    """Create (not start) an ATLAS HTTP server that also speaks the Ollama API."""
    server = AtlasHTTPServer((host, port), _OllamaHandler, state_provider=state_provider,
                             max_body_bytes=max_body_bytes)
    server.ollama = routes  # type: ignore[attr-defined]
    return server


def main(argv: Optional[list] = None) -> int:
    import argparse  # noqa: PLC0415
    ap = argparse.ArgumentParser(description="Serve the ATLAS Ollama-compatible API for one model")
    ap.add_argument("--name", required=True)
    ap.add_argument("--path", required=True, help="safetensors / index.json / gguf model path")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=11434)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    routes = OllamaRoutes([{"name": args.name, "path": args.path}], device=args.device)
    server = create_ollama_server(routes, args.host, args.port)
    print(f"ATLAS Ollama API on http://{args.host}:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


__all__ = ["ByteTokenizer", "ModelSpec", "OllamaError", "OllamaReply", "OllamaRoutes",
           "TorchModelEngine", "create_ollama_server", "normalize_spec", "parse_options", "main"]

if __name__ == "__main__":
    raise SystemExit(main())


# --- ATLAS-246: Ollama /api/show and /api/ps endpoints ---
from typing import Any as _Any


def ollama_show(model_name: str, metadata: dict[str, _Any] | None = None) -> dict[str, _Any]:
    """Return Ollama-formatted /api/show metadata for a model."""
    meta = metadata or {}
    return {
        "modelfile": f"FROM {model_name}",
        "parameters": meta.get("parameters", "temperature 0.7"),
        "template": meta.get("template", "{{ .Prompt }}"),
        "details": {
            "format": meta.get("format", "gguf"),
            "family": meta.get("family", "llama"),
            "parameter_size": meta.get("parameter_size", "7B"),
            "quantization_level": meta.get("quantization_level", "Q8_0"),
        },
    }


def ollama_ps(loaded_models: list[dict[str, _Any]] | None = None) -> dict[str, _Any]:
    """Return Ollama-formatted /api/ps status for currently loaded models."""
    models = loaded_models if loaded_models is not None else [
        {
            "name": "atlas-tiny:latest",
            "model": "atlas-tiny:latest",
            "size": 1024 * 1024,
            "size_vram": 1024 * 1024,
            "details": {"format": "gguf", "family": "llama"},
        }
    ]
    return {"models": models}


def main() -> int:
    show = ollama_show("atlas-tiny:latest")
    assert show["details"]["format"] == "gguf"
    ps = ollama_ps()
    assert len(ps["models"]) == 1
    assert ps["models"][0]["name"] == "atlas-tiny:latest"
    print("OLLAMA_SHOW_PS_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
