"""SILICON-127: OpenAI `/v1/embeddings` endpoint powered by Pure-Silicon engine.

Framework-agnostic core plus a stdlib HTTP server:

* :class:`EmbeddingModel` - deterministic token embeddings: each
  token maps (via SHA-256-seeded generator) to a base vector; a text
  embeds as the mean of its token vectors, L2-normalized, computed
  on CUDA when available.  Identical texts embed identically on any
  machine; texts sharing tokens are closer than disjoint texts.
* :func:`handle_embeddings_request` - OpenAI-compatible request
  handling: ``input`` as str / list[str] / list[list[int]],
  ``model``, ``dimensions`` (truncate + renormalize before output),
  ``encoding_format`` ``float`` | ``base64`` (float32 little-endian),
  and ``user``.  Errors are OpenAI-shaped
  ``{"error": {"message", "type", "code"}}`` with HTTP 400.
* :func:`make_server` - stdlib ``ThreadingHTTPServer`` exposing
  ``POST /v1/embeddings`` and ``GET /healthz`` for live testing.

Zero llama.cpp dependency.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional, Sequence

import torch

__all__ = [
    "EmbeddingModel", "handle_embeddings_request", "make_server",
    "tokenize", "EmbeddingsError",
]

_TOKEN_RE = re.compile(r"[a-z0-9]+|[^\s\w]", re.IGNORECASE)


class EmbeddingsError(ValueError):
    def __init__(self, message: str, code: str = "invalid_request_error"):
        super().__init__(message)
        self.message = message
        self.code = code


def tokenize(text: str) -> list:
    return _TOKEN_RE.findall(text.lower())


def _token_seed(token: str) -> int:
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**63)


class EmbeddingModel:
    def __init__(self, dim: int = 256, device: Optional[str] = None,
                 model_name: str = "pure-silicon-embed-256"):
        if dim < 8:
            raise EmbeddingsError("embedding dim must be >= 8")
        self.dim = dim
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self._cache: dict = {}

    def token_vector(self, token: str) -> torch.Tensor:
        cached = self._cache.get(token)
        if cached is not None:
            return cached
        gen = torch.Generator(device="cpu")
        gen.manual_seed(_token_seed(token))
        vec = torch.randn(self.dim, generator=gen, dtype=torch.float32)
        vec = vec.to(self.device)
        self._cache[token] = vec
        return vec

    def embed_tokens(self, tokens: Sequence) -> torch.Tensor:
        if not tokens:
            raise EmbeddingsError("embedding input must not be empty")
        vecs = []
        for t in tokens:
            if isinstance(t, int):
                vecs.append(self.token_vector(f"tok:{t}"))
            else:
                vecs.append(self.token_vector(str(t)))
        stacked = torch.stack(vecs)
        pooled = stacked.mean(dim=0)
        norm = pooled.norm()
        if float(norm) == 0.0:
            raise EmbeddingsError("embedding input produced a zero vector")
        return pooled / norm

    def embed_texts(self, texts: Sequence[str]) -> torch.Tensor:
        rows = []
        for t in texts:
            toks = tokenize(t)
            if not toks:
                raise EmbeddingsError("embedding input text must not be empty")
            rows.append(self.embed_tokens(toks))
        return torch.stack(rows)

    def count_tokens(self, texts: Sequence[str]) -> int:
        return sum(len(tokenize(t)) for t in texts)


def _encode(vec: torch.Tensor, encoding_format: str):
    vals = [float(v) for v in vec.reshape(-1).tolist()]
    if encoding_format == "float":
        return vals
    if encoding_format == "base64":
        raw = struct.pack(f"<{len(vals)}f", *vals)
        return base64.b64encode(raw).decode("ascii")
    raise EmbeddingsError(
        f"encoding_format must be 'float' or 'base64', got {encoding_format!r}")


def handle_embeddings_request(payload, model_obj: Optional[EmbeddingModel] = None) -> tuple:
    """(status, doc) implementing the OpenAI embeddings schema."""
    model_obj = model_obj or EmbeddingModel()
    try:
        if not isinstance(payload, dict):
            raise EmbeddingsError("request body must be a JSON object")
        raw_input = payload.get("input")
        if raw_input is None:
            raise EmbeddingsError("missing required parameter: 'input'")
        encoding_format = payload.get("encoding_format", "float")
        if encoding_format not in ("float", "base64"):
            raise EmbeddingsError(
                f"encoding_format must be 'float' or 'base64', got {encoding_format!r}")
        dimensions = payload.get("dimensions")
        if dimensions is not None:
            if isinstance(dimensions, bool) or not isinstance(dimensions, int) \
                    or dimensions < 1 or dimensions > model_obj.dim:
                raise EmbeddingsError(
                    f"dimensions must be an integer in [1, {model_obj.dim}]")

        # Normalize inputs to a list of token-lists (or texts)
        if isinstance(raw_input, str):
            texts = [raw_input]
            rows = model_obj.embed_texts(texts)
            n_tokens = model_obj.count_tokens(texts)
        elif isinstance(raw_input, list) and raw_input and all(
                isinstance(x, str) for x in raw_input):
            texts = list(raw_input)
            rows = model_obj.embed_texts(texts)
            n_tokens = model_obj.count_tokens(texts)
        elif isinstance(raw_input, list) and raw_input and all(
                isinstance(x, list) for x in raw_input):
            rows_list = []
            n_tokens = 0
            for ids in raw_input:
                if not ids or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
                    raise EmbeddingsError("token-id inputs must be non-empty lists of integers")
                n_tokens += len(ids)
                rows_list.append(model_obj.embed_tokens(ids))
            rows = torch.stack(rows_list)
        else:
            raise EmbeddingsError(
                "input must be a string, list of strings, or list of token-id lists")

        data = []
        for i in range(rows.shape[0]):
            vec = rows[i]
            if dimensions is not None:
                vec = vec[:dimensions]
                vec = vec / vec.norm()
            data.append({"object": "embedding", "index": i,
                         "embedding": _encode(vec, encoding_format)})
        doc = {
            "object": "list",
            "data": data,
            "model": str(payload.get("model", model_obj.model_name)),
            "usage": {"prompt_tokens": int(n_tokens), "total_tokens": int(n_tokens)},
        }
        return 200, doc
    except EmbeddingsError as exc:
        return 400, {"error": {"message": exc.message,
                               "type": "invalid_request_error",
                               "param": None, "code": exc.code}}


def make_server(host: str = "127.0.0.1", port: int = 0,
                model_obj: Optional[EmbeddingModel] = None):
    model_obj = model_obj or EmbeddingModel()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, status, doc):
            body = json.dumps(doc).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/healthz":
                self._send(200, {"status": "ok", "model": model_obj.model_name,
                                 "backend": model_obj.device, "dim": model_obj.dim})
            elif self.path == "/v1/models" or self.path == "/models":
                self._send(200, {"object": "list", "data": [
                    {"id": model_obj.model_name, "object": "model",
                     "owned_by": "pure-silicon"}]})
            else:
                self._send(404, {"error": {"message": f"unknown path {self.path}",
                                           "type": "invalid_request_error",
                                           "code": "not_found"}})

        def do_POST(self):
            if self.path not in ("/v1/embeddings", "/embeddings"):
                self._send(404, {"error": {"message": f"unknown path {self.path}",
                                           "type": "invalid_request_error",
                                           "code": "not_found"}})
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                payload = json.loads(raw.decode("utf-8") or "{}")
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                self._send(400, {"error": {"message": f"invalid JSON body: {exc}",
                                           "type": "invalid_request_error",
                                           "code": "invalid_request_error"}})
                return
            status, doc = handle_embeddings_request(payload, model_obj)
            self._send(status, doc)

    server = ThreadingHTTPServer((host, port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server
