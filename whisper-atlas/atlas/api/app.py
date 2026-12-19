"""Unified Whisper ATLAS Live Server (OpenAI + Ollama + Management API + Web Dashboard).

Mounts every Whisper ATLAS subsystem on a single local ``ThreadingHTTPServer``
(default ``http://127.0.0.1:11435``):

* **Web Dashboard:** ``GET /``, ``/css/*``, ``/js/*`` (served from ``dashboard/``)
* **OpenAI API:** ``GET /v1/models``, ``GET /v1/models/{id}``,
  ``POST /v1/chat/completions`` (SSE streaming + JSON)
* **Ollama API:** ``GET /api/tags``, ``GET /api/version``, ``POST /api/show``,
  ``POST /api/generate``, ``POST /api/chat``
* **ATLAS Management & Telemetry:**
  ``GET /health``, ``GET /ready``, ``GET /metrics``,
  ``GET /v1/atlas/models``, ``POST /v1/atlas/discover``,
  ``POST /v1/atlas/register``, ``DELETE /v1/atlas/models/{id}``,
  ``GET /v1/atlas/models/{id}/inspect``,
  ``POST /v1/atlas/models/{id}/load``, ``POST /v1/atlas/models/{id}/unload``,
  ``GET /v1/atlas/hardware``, ``GET /v1/atlas/logs``

Zero weight duplication: models are registered by canonical path reference and
loaded via read-only memory mapping directly from their existing disk locations.
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import os
import platform
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

if TYPE_CHECKING:
    from atlas.silicon.api_perf_toggles import PerformanceController
    from atlas.silicon.api_moe_profile import MoeProfileController
    from atlas.silicon.api_steering import SteeringController

from atlas.api.routes_openai import format_chat_prompt, handle_models_route, openai_error
from atlas.api.static import ALLOWED_EXTENSIONS, CONTENT_TYPES, DEFAULT_ROOT
from atlas.backends.registry import default_registry
from atlas.native.cutover.default_backend_switch import NativeBackendPlugin
from atlas.discovery import scan_roots
from atlas.inspector import inspect_model
from atlas.native.perf.sse_ring_buffer import SSERingBuffer
from atlas.native.cutover.atlas_web_ui import telemetry_snapshot
from atlas.native.text.think_splitter import split_reasoning
from atlas.registry import ModelRegistry
from atlas.sources.factory import open_tensor_source

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11435
DEFAULT_DB = Path.home() / ".whisper_atlas" / "registry.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class LoadedModel:
    alias: str
    model_id: str
    source_path: str
    device: str
    dtype: str
    source: Any
    model: Any
    tokenizer: Any
    loaded_at: str = field(default_factory=_utc_now)
    load_seconds: float = 0.0
    vram_bytes: int = 0


class _FallbackByteTokenizer:
    """Minimal byte-level tokenizer for tiny golden fixtures without vocab files."""

    def encode_chat(self, messages: list[dict[str, str]]) -> list[int]:
        prompt = format_chat_prompt(messages)
        return list(prompt.encode("utf-8"))

    def encode_text(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode_tokens(self, ids: list[int]) -> str:
        return "".join(f"<{i}>" for i in ids)

    def stop_ids(self) -> set[int]:
        return set()


class _HFTokenizerAdapter:
    """Wraps a local HuggingFace tokenizer (loaded strictly with local_files_only=True)."""

    def __init__(self, tok: Any):
        self._tok = tok

    def encode_chat(self, messages: list[dict[str, str]]) -> list[int]:
        if hasattr(self._tok, "apply_chat_template") and getattr(self._tok, "chat_template", None):
            try:
                text = self._tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                return list(self._tok.encode(text, add_special_tokens=False))
            except Exception:
                pass
        # Standard ChatML fallback
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m.get('role', 'user')}\n{m.get('content', '')}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return list(self._tok.encode("".join(parts), add_special_tokens=False))

    def encode_text(self, text: str) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=False))

    def decode_tokens(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=True)

    def stop_ids(self) -> set[int]:
        stops: set[int] = set()
        eos = getattr(self._tok, "eos_token_id", None)
        if isinstance(eos, int):
            stops.add(eos)
        elif isinstance(eos, list):
            stops.update(int(x) for x in eos)
        for tok_str in ("<|im_end|>", "<|endoftext|>", "</s>"):
            try:
                tid = self._tok.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0:
                    stops.add(tid)
            except Exception:
                pass
        return stops


def _load_tokenizer(model_path: str) -> Any:
    p = Path(model_path)
    tok_dir = p if p.is_dir() else p.parent
    if any((tok_dir / fn).exists() for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json")):
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
            return _HFTokenizerAdapter(tok)
        except Exception:
            pass
    return _FallbackByteTokenizer()


class AtlasRuntimeManager:
    """Manages registered models, zero-copy loading, GPU/CPU inference, and telemetry."""

    def __init__(self, db_path: str | Path | None = None):
        db = Path(db_path) if db_path else DEFAULT_DB
        db.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(db)
        self.registry = ModelRegistry(db_path=self.db_path)
        # The native plugin is the preferred production path. It is probed at
        # load time; installations without the native FFI retain the existing
        # tensor loader as a compatibility fallback.
        self.native_backend = NativeBackendPlugin()
        self._lock = threading.RLock()
        self._loaded: dict[str, LoadedModel] = {}
        self.silicon_steering: SteeringController | None = None
        self.silicon_moe_profile: MoeProfileController | None = None
        self.silicon_performance: PerformanceController | None = None
        self._logs: collections.deque[dict[str, Any]] = collections.deque(maxlen=250)
        self.active_requests = 0
        self.total_requests = 0
        self.total_tokens_generated = 0
        self.last_tokens_per_sec = 0.0
        self.started_at = time.time()
        self.log("INFO", "runtime", f"Whisper ATLAS runtime initialized (registry={self.db_path})")

    def log(self, level: str, component: str, message: str) -> None:
        self._logs.append({
            "ts": _utc_now(),
            "level": level,
            "component": component,
            "message": message,
        })

    def get_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        items = list(self._logs)
        return items[-limit:]

    def hardware_snapshot(self) -> dict[str, Any]:
        gpus: list[dict[str, Any]] = []
        cuda_ok = False
        try:
            import torch
            cuda_ok = bool(torch.cuda.is_available())
            if cuda_ok:
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    free_b, total_b = torch.cuda.mem_get_info(i)
                    alloc_b = torch.cuda.memory_allocated(i)
                    gpus.append({
                        "index": i,
                        "device": f"cuda:{i}",
                        "name": props.name,
                        "total_vram_mb": round(total_b / (1024 * 1024), 1),
                        "free_vram_mb": round(free_b / (1024 * 1024), 1),
                        "used_vram_mb": round((total_b - free_b) / (1024 * 1024), 1),
                        "atlas_allocated_mb": round(alloc_b / (1024 * 1024), 1),
                        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
                    })
        except Exception:
            pass
        reg = default_registry()
        selected = reg.select(prefer="cuda" if cuda_ok else "cpu").name()
        if cuda_ok and selected == "cpu-native":
            selected = "torch-cuda"
        return {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count() or 1,
            "cuda_available": cuda_ok,
            "gpus": gpus,
            "backends": reg.names(),
            "selected_backend": selected,
            "uptime_s": round(time.time() - self.started_at, 1),
            "active_requests": self.active_requests,
            "total_requests": self.total_requests,
            "total_tokens_generated": self.total_tokens_generated,
            "last_tokens_per_sec": round(self.last_tokens_per_sec, 2),
        }

    def list_models_rich(self) -> list[dict[str, Any]]:
        models = self.registry.list_models()
        out = []
        with self._lock:
            for m in models:
                key = m.alias or m.model_id
                loaded = self._loaded.get(key) or self._loaded.get(m.model_id)
                exists = Path(m.canonical_path).exists()
                out.append({
                    "model_id": m.model_id,
                    "alias": m.alias or m.model_id,
                    "path": m.canonical_path,
                    "format": m.model_format,
                    "size_bytes": m.total_bytes,
                    "available": exists,
                    "loaded": loaded is not None,
                    "device": loaded.device if loaded else None,
                    "dtype": loaded.dtype if loaded else None,
                    "load_seconds": round(loaded.load_seconds, 2) if loaded else None,
                    "vram_mb": round(loaded.vram_bytes / (1024 * 1024), 1) if loaded else 0.0,
                })
        return out

    def load_model(self, alias_or_id: str, device: str | None = None) -> LoadedModel:
        with self._lock:
            rec = self.registry.get_model(alias_or_id)
            if rec is None:
                # Drop-in fallback: if a client sends a generic model name (like raw llama-server's
                # default model string) and a model is already loaded, route straight to it.
                if self._loaded:
                    return next(iter(self._loaded.values()))
                raise KeyError(f"Model not registered: {alias_or_id}")
            key = rec.alias or rec.model_id
            if key in self._loaded:
                return self._loaded[key]

            if self.native_backend.is_available():
                t0 = time.perf_counter()
                src = open_tensor_source(rec.canonical_path)
                try:
                    tokenizer = _load_tokenizer(rec.canonical_path)
                    plugin = NativeBackendPlugin(self.native_backend.backend, tokenizer)
                    plugin.load(src, {"device": device or "auto", "model_id": rec.model_id,
                                      "format": rec.model_format})
                except Exception:
                    src.close()
                    raise
                elapsed = time.perf_counter() - t0
                lm = LoadedModel(alias=key, model_id=rec.model_id,
                                 source_path=rec.canonical_path, device=plugin.device,
                                 dtype=plugin.dtype, source=plugin, model=plugin,
                                 tokenizer=tokenizer, load_seconds=elapsed, vram_bytes=0)
                self._loaded[key] = lm
                self.log("INFO", "loader", f"Loaded {key} with native backend {plugin.backend.name()} in {elapsed:.2f}s")
                return lm

            import torch
            from atlas.backends.torch_cuda_model import TorchCudaModel

            t0 = time.perf_counter()
            if rec.model_format == "gguf":
                from atlas.backends.gguf_cuda_plugin import GgufCudaPluginModel, find_gguf_engine

                # Prefer the native zero-copy GGUF CUDA backend for production GGUF models
                # (Gemma-4, Qwen3.5/3.6/4 MoE, DeepSeek-V2, IQ4_XS, Q4_K_M, Q6_K, etc.)
                if find_gguf_engine() is not None and rec.total_bytes >= 50 * 1024 * 1024:
                    # Free VRAM from previously loaded models before fitting a large GGUF across GPUs
                    for existing_key in list(self._loaded.keys()):
                        if existing_key != key:
                            self.unload_model(existing_key)
                    self.log("INFO", "loader", f"Loading GGUF {key} ({rec.total_bytes/1e9:.2f} GB) via zero-copy GGUF CUDA backend (--fit on)")
                    plugin = GgufCudaPluginModel(rec.canonical_path, alias=key)
                    elapsed = time.perf_counter() - t0
                    lm = LoadedModel(
                        alias=key,
                        model_id=rec.model_id,
                        source_path=rec.canonical_path,
                        device=plugin.device,
                        dtype=plugin.dtype,
                        source=plugin,
                        model=plugin,
                        tokenizer=None,
                        load_seconds=elapsed,
                        vram_bytes=0,
                    )
                    self._loaded[key] = lm
                    self.log("INFO", "loader", f"Loaded GGUF {key} in {elapsed:.2f}s ({plugin.dtype}, {plugin.device})")
                    return lm

                from atlas.api.runtime_phase2 import UniversalStreamModel, load_phase2_tokenizer
                from atlas.backends.universal_transformer import Placement, UniversalTransformer
                from atlas.sources.gguf_source import GgufTensorSource

                dev = device or ("cuda:0" if torch.cuda.is_available() and rec.total_bytes < 4 * 1024**3 else "cpu")
                self.log("INFO", "loader", f"Loading GGUF {key} from {rec.canonical_path} onto {dev} via Phase 2 UniversalTransformer (zero-copy mmap)")
                before_vram = torch.cuda.memory_allocated(dev) if dev.startswith("cuda") and torch.cuda.is_available() else 0
                src = GgufTensorSource(rec.canonical_path, packed_quants=True)
                try:
                    engine = UniversalTransformer.from_source(src)
                    if dev != "cpu":
                        engine = UniversalTransformer.from_source(
                            src,
                            placement=Placement(
                                embed=dev,
                                layers=tuple(dev for _ in range(engine.cfg.num_layers)),
                                head=dev,
                            ),
                        )
                except Exception:
                    src.close()
                    raise
                after_vram = torch.cuda.memory_allocated(dev) if dev.startswith("cuda") and torch.cuda.is_available() else 0
                tok = load_phase2_tokenizer(rec.canonical_path)
                elapsed = time.perf_counter() - t0
                stream_model = UniversalStreamModel(engine, dev)
                lm = LoadedModel(
                    alias=key,
                    model_id=rec.model_id,
                    source_path=rec.canonical_path,
                    device=dev,
                    dtype=stream_model.dtype,
                    source=src,
                    model=stream_model,
                    tokenizer=tok,
                    load_seconds=elapsed,
                    vram_bytes=max(0, after_vram - before_vram),
                )
                self._loaded[key] = lm
                self.log("INFO", "loader", f"Loaded GGUF {key} in {elapsed:.2f}s ({lm.dtype}, {lm.vram_bytes/1e6:.1f} MB VRAM)")
                return lm

            dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
            self.log("INFO", "loader", f"Loading {key} from {rec.canonical_path} onto {dev} (zero-copy mmap)")
            before_vram = torch.cuda.memory_allocated(dev) if dev.startswith("cuda") and torch.cuda.is_available() else 0
            src = open_tensor_source(rec.canonical_path)
            try:
                model = TorchCudaModel.from_source(src, device=dev, dtype="auto")
            except Exception:
                src.close()
                raise
            after_vram = torch.cuda.memory_allocated(dev) if dev.startswith("cuda") and torch.cuda.is_available() else 0
            tok = _load_tokenizer(rec.canonical_path)
            elapsed = time.perf_counter() - t0
            lm = LoadedModel(
                alias=key,
                model_id=rec.model_id,
                source_path=rec.canonical_path,
                device=dev,
                dtype=str(model.dtype).replace("torch.", ""),
                source=src,
                model=model,
                tokenizer=tok,
                load_seconds=elapsed,
                vram_bytes=max(0, after_vram - before_vram),
            )
            self._loaded[key] = lm
            self.log("INFO", "loader", f"Loaded {key} in {elapsed:.2f}s ({lm.dtype}, {lm.vram_bytes/1e6:.1f} MB VRAM)")
            return lm

    def unload_model(self, alias_or_id: str) -> bool:
        with self._lock:
            rec = self.registry.get_model(alias_or_id)
            key = (rec.alias or rec.model_id) if rec else alias_or_id
            lm = self._loaded.pop(key, None)
            if lm is None:
                return False
            try:
                lm.source.close()
            except Exception:
                pass
            del lm.model
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            self.log("INFO", "loader", f"Unloaded {key} and released GPU/CPU memory")
            return True

    def generate_chat_stream(
        self,
        alias_or_id: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> Iterator[str]:
        lm = self.load_model(alias_or_id)
        if hasattr(lm.model, "chat_stream"):
            self.active_requests += 1
            self.total_requests += 1
            t0 = time.perf_counter()
            chunks = 0
            try:
                for delta in lm.model.chat_stream(
                    messages,
                    max_tokens=max(1, min(int(max_tokens), 4096)),
                    temperature=float(temperature),
                    top_p=float(top_p),
                ):
                    chunks += 1
                    self.total_tokens_generated += 1
                    yield delta
            finally:
                dt = max(1e-6, time.perf_counter() - t0)
                if chunks:
                    self.last_tokens_per_sec = chunks / dt
                    self.log(
                        "INFO",
                        "inference",
                        f"{lm.alias}: {chunks} chunks in {dt:.2f}s ({self.last_tokens_per_sec:.1f} tok/s)",
                    )
                self.active_requests = max(0, self.active_requests - 1)
            return

        prompt_ids = lm.tokenizer.encode_chat(messages)
        stop_ids = lm.tokenizer.stop_ids()
        self.active_requests += 1
        self.total_requests += 1
        t0 = time.perf_counter()
        generated_ids: list[int] = []
        emitted_text = ""
        try:
            for tid in lm.model.generate_stream(
                prompt_ids,
                max_tokens=max(1, min(int(max_tokens), 2048)),
                temperature=float(temperature),
                top_p=float(top_p),
                stop_token_ids=stop_ids,
            ):
                generated_ids.append(tid)
                self.total_tokens_generated += 1
                full = lm.tokenizer.decode_tokens(generated_ids)
                delta = full[len(emitted_text):]
                if delta:
                    emitted_text = full
                    yield delta
        finally:
            dt = max(1e-6, time.perf_counter() - t0)
            if generated_ids:
                self.last_tokens_per_sec = len(generated_ids) / dt
                self.log(
                    "INFO",
                    "inference",
                    f"{lm.alias}: {len(generated_ids)} tokens in {dt:.2f}s ({self.last_tokens_per_sec:.1f} tok/s)",
                )
            self.active_requests = max(0, self.active_requests - 1)


class UnifiedAtlasServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address: tuple[str, int], runtime: AtlasRuntimeManager, dashboard_root: Path):
        self.runtime = runtime
        self.dashboard_root = dashboard_root
        super().__init__(address, UnifiedAtlasHandler)


class UnifiedAtlasHandler(BaseHTTPRequestHandler):
    server: UnifiedAtlasServer  # type: ignore[assignment]
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def _serve_static(self, rel_path: str) -> None:
        clean = rel_path.lstrip("/") or "index.html"
        target = (self.server.dashboard_root / clean).resolve()
        root = self.server.dashboard_root.resolve()
        if not str(target).startswith(str(root)) or not target.is_file():
            self._send_json(404, {"error": f"not found: /{clean}"})
            return
        ext = target.suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            self._send_json(404, {"error": "forbidden asset type"})
            return
        data = target.read_bytes()
        ctype = CONTENT_TYPES.get(ext, "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        rt = self.server.runtime

        if path == "/ui":
            self._serve_static("ui.html")
            return
        if path == "/ui/telemetry":
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            payload = json.dumps(telemetry_snapshot(rt), allow_nan=False).encode("utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
            return

        if path == "/v1/atlas/performance":
            from atlas.silicon.api_perf_toggles import handle_performance_route
            response = handle_performance_route("GET", path, None, rt.silicon_performance)
            if response is None:
                raise RuntimeError("performance GET route was not handled")
            self._send_json(*response)
            return

        if path == "/v1/atlas/moe/profile":
            from atlas.silicon.api_moe_profile import handle_moe_profile_route
            response = handle_moe_profile_route("GET", path, None, rt.silicon_moe_profile)
            if response is None:
                raise RuntimeError("MoE profile GET route was not handled")
            self._send_json(*response)
            return

        if path == "/v1/atlas/steering":
            from atlas.silicon.api_steering import handle_steering_route
            response = handle_steering_route("GET", path, None, rt.silicon_steering)
            if response is None:
                raise RuntimeError("steering GET route was not handled")
            self._send_json(*response)
            return

        if path in ("/v1/system/gpus", "/v1/silicon/backends"):
            from atlas.api.silicon_gpu_routes import handle_silicon_gpu_route
            response = handle_silicon_gpu_route(path)
            if response is not None:
                self._send_json(*response)
                return

        if path == "/health":
            self._send_json(200, {
                "status": "ok",
                "service": "whisper-atlas",
                "version": "2.0.0",
                "profile": os.environ.get("ATLAS_PROFILE", "default"),
                "backend": os.environ.get("ATLAS_BACKEND", "auto"),
                "ts": _utc_now(),
            })
            return
        if path == "/ready":
            self._send_json(200, {"ready": True, "models": len(rt.registry.list_models())})
            return
        if path == "/metrics":
            hw = rt.hardware_snapshot()
            self._send_json(200, hw)
            return
        if path == "/v1/atlas/metrics":
            from atlas.native.perf.metrics_endpoint import render_metrics

            formats = urllib.parse.parse_qs(parsed.query, keep_blank_values=True).get("format", ["json"])
            if len(formats) != 1 or formats[0] not in ("json", "prometheus"):
                self._send_json(400, openai_error("format must be json or prometheus", code="invalid_format"))
                return
            ctype, data = render_metrics(rt.hardware_snapshot(), formats[0])
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/v1/models" or path.startswith("/v1/models/"):
            status, payload = handle_models_route("GET", path, rt.registry)  # type: ignore[misc]
            if path == "/v1/models" and status == 200 and isinstance(payload, dict) and isinstance(payload.get("data"), list) and rt._loaded:
                loaded_keys = set(rt._loaded.keys()) | {lm.model_id for lm in rt._loaded.values()}
                data = payload["data"]
                loaded_items = [item for item in data if item.get("id") in loaded_keys]
                if loaded_items:
                    if os.environ.get("ATLAS_PROFILE", "").strip().lower() == "swarm":
                        payload["data"] = loaded_items
                    else:
                        other_items = [item for item in data if item.get("id") not in loaded_keys]
                        payload["data"] = loaded_items + other_items
            self._send_json(status, payload)
            return
        if path == "/api/tags":
            models = rt.list_models_rich()
            self._send_json(200, {
                "models": [
                    {
                        "name": m["alias"],
                        "model": m["alias"],
                        "size": m["size_bytes"],
                        "details": {"format": m["format"]},
                    }
                    for m in models
                ]
            })
            return
        if path == "/api/version":
            self._send_json(200, {"version": "0.2.0-atlas"})
            return
        if path == "/v1/atlas/models":
            self._send_json(200, {"models": rt.list_models_rich()})
            return
        if path.startswith("/v1/atlas/models/") and path.endswith("/compat"):
            alias = urllib.parse.unquote(path[len("/v1/atlas/models/"):-len("/compat")])
            rec = rt.registry.get_model(alias)
            if rec is None:
                self._send_json(404, {"error": f"model not found: {alias}"})
                return
            try:
                from atlas.api.phase2_routes import Phase2Routes
                p2 = Phase2Routes(registry=rt.registry)
                self._send_json(200, p2.get_compat(alias))
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if path.startswith("/v1/atlas/models/") and path.endswith("/plan"):
            alias = urllib.parse.unquote(path[len("/v1/atlas/models/"):-len("/plan")])
            rec = rt.registry.get_model(alias)
            if rec is None:
                self._send_json(404, {"error": f"model not found: {alias}"})
                return
            try:
                from atlas.api.phase2_routes import Phase2Routes
                hw = rt.hardware_snapshot()
                g0 = int(hw["gpus"][0]["free_vram_mb"]) if len(hw["gpus"]) >= 1 else 0
                g1 = int(hw["gpus"][1]["free_vram_mb"]) if len(hw["gpus"]) >= 2 else 0
                p2 = Phase2Routes(registry=rt.registry)
                self._send_json(200, p2.get_plan(alias, gpu0_vram_mb=g0, gpu1_vram_mb=g1))
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if path.startswith("/v1/atlas/models/") and path.endswith("/inspect"):
            alias = urllib.parse.unquote(path[len("/v1/atlas/models/"):-len("/inspect")])
            rec = rt.registry.get_model(alias)
            if rec is None:
                self._send_json(404, {"error": f"model not found: {alias}"})
                return
            try:
                p = Path(rec.canonical_path)
                target_file = p / "model.safetensors" if p.is_dir() and (p / "model.safetensors").is_file() else p
                if target_file.is_dir():
                    hits = sorted(target_file.glob("*.safetensors")) or sorted(target_file.glob("*.gguf"))
                    if hits:
                        target_file = hits[0]
                info = inspect_model(target_file)
                self._send_json(200, {"alias": rec.alias or rec.model_id, "path": rec.canonical_path, "inspect": info})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if path == "/v1/atlas/discover/defaults":
            from atlas.discovery_universal import default_model_roots
            self._send_json(200, {"roots": default_model_roots()})
            return
        if path == "/v1/atlas/hardware":
            self._send_json(200, rt.hardware_snapshot())
            return
        if path == "/v1/atlas/logs":
            self._send_json(200, {"logs": rt.get_logs(150)})
            return
        if path in ("/", "/silicon_controls.js") or path.startswith(("/index.html", "/js/", "/css/")):
            self._serve_static(path)
            return
        self._send_json(404, openai_error(f"unknown route {path}", code="not_found"))

    def do_DELETE(self) -> None:  # noqa: N802
        path = urllib.parse.urlsplit(self.path).path
        rt = self.server.runtime
        if path.startswith("/v1/atlas/models/"):
            alias = urllib.parse.unquote(path[len("/v1/atlas/models/"):])
            rt.unload_model(alias)
            ok = rt.registry.unregister_model(alias)
            if not ok:
                self._send_json(404, {"error": f"model not found: {alias}"})
                return
            rt.log("INFO", "registry", f"Unregistered {alias} (original weight files untouched)")
            self._send_json(200, {"unregistered": alias})
            return
        self._send_json(404, {"error": f"unknown route {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = urllib.parse.urlsplit(self.path).path
        rt = self.server.runtime
        if path in ("/v1/atlas/steering", "/v1/atlas/moe/profile", "/v1/atlas/performance"):
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, openai_error("invalid Content-Length", code="invalid_request"))
                return
            if not 0 <= length <= 4096:
                self._send_json(413, openai_error("control request exceeds 4096 bytes", code="request_too_large"))
                return
        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json(400, openai_error(f"invalid JSON: {exc}", code="invalid_json"))
            return

        if path == "/v1/atlas/performance":
            from atlas.silicon.api_perf_toggles import handle_performance_route
            response = handle_performance_route("POST", path, body, rt.silicon_performance)
            if response is None:
                raise RuntimeError("performance POST route was not handled")
            if response[0] == 200:
                rt.log("INFO", "performance", "Updated bound session performance controls")
            self._send_json(*response)
            return

        if path == "/v1/atlas/moe/profile":
            from atlas.silicon.api_moe_profile import handle_moe_profile_route
            response = handle_moe_profile_route("POST", path, body, rt.silicon_moe_profile)
            if response is None:
                raise RuntimeError("MoE profile POST route was not handled")
            if response[0] == 200:
                rt.log("INFO", "moe", f"MoE profile action {body['action']} on layer {body['layer']}")
            self._send_json(*response)
            return

        if path == "/v1/atlas/steering":
            from atlas.silicon.api_steering import handle_steering_route
            response = handle_steering_route("POST", path, body, rt.silicon_steering)
            if response is None:
                raise RuntimeError("steering POST route was not handled")
            if response[0] == 200:
                rt.log("INFO", "steering", f"Updated activation steering layer {body['layer']}")
            self._send_json(*response)
            return

        if path == "/v1/atlas/discover/auto":
            from atlas.discovery_universal import discover_all_ecosystems
            found = discover_all_ecosystems(max_depth=int(body.get("max_depth", 4)))
            rt.log("INFO", "discovery", f"Universal auto-scan found {len(found)} model(s) across Ollama/LM Studio/HF/local")
            self._send_json(200, {"discovered": found})
            return

        if path == "/v1/atlas/discover":
            raw_paths = body.get("paths") or []
            if isinstance(raw_paths, str):
                raw_paths = [raw_paths]
            roots = [Path(p) for p in raw_paths if Path(p).exists()]
            if not roots:
                self._send_json(400, {"error": "no existing directories provided"})
                return
            found = scan_roots(roots, max_depth=int(body.get("max_depth", 3)))
            rt.log("INFO", "discovery", f"Scanned {len(roots)} root(s): found {len(found)} model(s)")
            self._send_json(200, {
                "discovered": [
                    {
                        "path": str(m.path),
                        "format": m.format,
                        "size_bytes": m.size_bytes,
                        "files": [str(f) for f in m.files],
                    }
                    for m in found
                ]
            })
            return

        if path == "/v1/atlas/register":
            src_path = body.get("path")
            alias = body.get("alias") or None
            if not src_path or not Path(src_path).exists():
                self._send_json(400, {"error": f"path does not exist: {src_path}"})
                return
            try:
                rec = rt.registry.register_model(str(src_path), alias=alias)
                rt.log("INFO", "registry", f"Registered {rec.alias or rec.model_id} -> {rec.canonical_path} (zero-copy)")
                self._send_json(200, {
                    "model_id": rec.model_id,
                    "alias": rec.alias or rec.model_id,
                    "path": rec.canonical_path,
                    "format": rec.model_format,
                    "size_bytes": rec.total_bytes,
                })
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if path.startswith("/v1/atlas/models/") and path.endswith("/load"):
            alias = urllib.parse.unquote(path[len("/v1/atlas/models/"):-len("/load")])
            try:
                lm = rt.load_model(alias, device=body.get("device"))
                self._send_json(200, {
                    "loaded": lm.alias,
                    "device": lm.device,
                    "dtype": lm.dtype,
                    "load_seconds": round(lm.load_seconds, 2),
                    "vram_mb": round(lm.vram_bytes / (1024 * 1024), 1),
                })
            except Exception as exc:
                rt.log("ERROR", "loader", f"Failed to load {alias}: {exc}")
                self._send_json(400, {"error": str(exc)})
            return

        if path.startswith("/v1/atlas/models/") and path.endswith("/unload"):
            alias = urllib.parse.unquote(path[len("/v1/atlas/models/"):-len("/unload")])
            ok = rt.unload_model(alias)
            self._send_json(200, {"unloaded": alias, "was_loaded": ok})
            return

        if path == "/v1/chat/completions":
            self._handle_openai_chat(body)
            return

        if path in ("/api/chat", "/api/generate"):
            self._handle_ollama_gen(path, body)
            return

        if path == "/api/show":
            name = body.get("name") or body.get("model") or ""
            rec = rt.registry.get_model(name)
            if rec is None:
                self._send_json(404, {"error": f"model '{name}' not found"})
                return
            self._send_json(200, {
                "modelfile": f"FROM {rec.canonical_path}",
                "details": {"format": rec.model_format, "path": rec.canonical_path},
            })
            return

        self._send_json(404, openai_error(f"unknown route {path}", code="not_found"))

    def _handle_openai_chat(self, body: dict[str, Any]) -> None:
        rt = self.server.runtime
        model_name = body.get("model")
        if not model_name:
            if rt._loaded:
                model_name = next(iter(rt._loaded.keys()))
            else:
                listed = rt.list_models_rich()
                if listed:
                    model_name = listed[0]["alias"]
        messages = body.get("messages")
        if not model_name or not isinstance(messages, list) or not messages:
            self._send_json(400, openai_error("model and non-empty messages are required", code="invalid_request"))
            return
        max_tokens = int(body.get("max_tokens") or 1024)
        temperature = float(0.7 if body.get("temperature") is None else body.get("temperature"))
        top_p = float(0.95 if body.get("top_p") is None else body.get("top_p"))
        stream = bool(body.get("stream", False))
        cmpl_id = f"chatcmpl-atlas-{int(time.time() * 1000)}"
        created = int(time.time())

        try:
            # Load & validate compatibility BEFORE sending 200 OK headers so
            # unsupported dtypes/architectures return a clear 400 JSON error.
            lm = rt.load_model(model_name)

            # Full OpenAI passthrough for native GGUF worker: preserves tools,
            # tool_choice, tool_calls, response_format, stop, usage, and SSE streaming
            # with zero stripped fields (required by Anna/Herman/Nexus swarm agents).
            if hasattr(lm.model, "base_url"):
                import urllib.request as _ureq
                import urllib.error as _uerr

                fwd = dict(body)
                fwd["model"] = lm.alias
                raw_req = json.dumps(fwd).encode("utf-8")
                req = _ureq.Request(
                    f"{lm.model.base_url}/v1/chat/completions",
                    data=raw_req,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                rt.active_requests += 1
                rt.total_requests += 1
                try:
                    with _ureq.urlopen(req, timeout=600.0) as resp:
                        if not stream:
                            resp_bytes = resp.read()
                            self.send_response(resp.status)
                            self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json; charset=utf-8"))
                            self.send_header("Content-Length", str(len(resp_bytes)))
                            self.send_header("Access-Control-Allow-Origin", "*")
                            self.end_headers()
                            self.wfile.write(resp_bytes)
                            return

                        self.send_response(resp.status)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        for raw_line in resp:
                            self.wfile.write(raw_line)
                            self.wfile.flush()
                        return
                except _uerr.HTTPError as herr:
                    err_bytes = herr.read()
                    self.send_response(herr.code)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(err_bytes)))
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(err_bytes)
                    return
                finally:
                    rt.active_requests = max(0, rt.active_requests - 1)

            gen = rt.generate_chat_stream(
                model_name, messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p
            )
            if not stream:
                fields: dict[str, list[str]] = {"content": [], "reasoning_content": []}
                for field, text in split_reasoning(gen):
                    fields[field].append(text)
                message = {"role": "assistant", "content": "".join(fields["content"])}
                if fields["reasoning_content"]:
                    message["reasoning_content"] = "".join(fields["reasoning_content"])
                self._send_json(200, {
                    "id": cmpl_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "message": message,
                        "finish_reason": "stop",
                    }],
                })
                return

            try:
                staging = SSERingBuffer()
            except (OSError, AttributeError) as exc:
                rt.log("WARNING", "inference", f"SSE page locking unavailable: {exc}; using pageable staging")
                staging = SSERingBuffer(pin=False)
            with staging:
                self._send_native_sse(gen, cmpl_id, created, model_name, staging)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            rt.log("ERROR", "inference", f"Chat error ({model_name}): {exc}")
            self._send_json(400, openai_error(str(exc), code="inference_error"))

    def _send_native_sse(
        self, gen: Iterator[str], cmpl_id: str, created: int, model_name: str,
        staging: SSERingBuffer,
    ) -> None:
        self.close_connection = True
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()
            for field, chunk in split_reasoning(gen):
                evt = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {field: chunk}, "finish_reason": None}],
                }
                staging.flush_frame(self.wfile, f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
            done_evt = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            staging.flush_frame(self.wfile, f"data: {json.dumps(done_evt)}\n\ndata: [DONE]\n\n".encode("utf-8"))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            self.server.runtime.log("ERROR", "inference", f"SSE stream failed ({model_name}): {exc}")
        finally:
            close = getattr(gen, "close", None)
            if close is not None:
                close()

    def _handle_ollama_gen(self, path: str, body: dict[str, Any]) -> None:
        rt = self.server.runtime
        model_name = body.get("model") or ""
        if path == "/api/chat":
            messages = body.get("messages") or []
        else:
            messages = [{"role": "user", "content": str(body.get("prompt") or "")}]
        opts = body.get("options") or {}
        max_tokens = int(opts.get("num_predict", 256))
        temperature = float(opts.get("temperature", 0.7))
        stream = bool(body.get("stream", False))
        try:
            rt.load_model(model_name)
            gen = rt.generate_chat_stream(
                model_name, messages, max_tokens=max_tokens, temperature=temperature
            )
            if not stream:
                text = "".join(gen)
                if path == "/api/chat":
                    self._send_json(200, {
                        "model": model_name,
                        "created_at": _utc_now(),
                        "message": {"role": "assistant", "content": text},
                        "done": True,
                    })
                else:
                    self._send_json(200, {
                        "model": model_name,
                        "created_at": _utc_now(),
                        "response": text,
                        "done": True,
                    })
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Connection", "close")
            self.end_headers()
            for chunk in gen:
                obj = (
                    {"model": model_name, "created_at": _utc_now(), "message": {"role": "assistant", "content": chunk}, "done": False}
                    if path == "/api/chat"
                    else {"model": model_name, "created_at": _utc_now(), "response": chunk, "done": False}
                )
                self.wfile.write((json.dumps(obj) + "\n").encode("utf-8"))
                self.wfile.flush()
            self.wfile.write((json.dumps({"model": model_name, "created_at": _utc_now(), "done": True}) + "\n").encode("utf-8"))
            self.wfile.flush()
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})


def run_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    db_path: str | Path | None = None,
    dashboard_root: Path | None = None,
    profile: str = "default",
    preload: str | None = None,
    backend: str = "auto",
    gpu_adapter: str | None = None,
) -> None:
    if profile:
        os.environ["ATLAS_PROFILE"] = profile
    if backend:
        os.environ["ATLAS_BACKEND"] = backend
    if gpu_adapter is not None:
        os.environ["ATLAS_GPU_ADAPTER"] = str(gpu_adapter)
    rt = AtlasRuntimeManager(db_path=db_path)
    if preload:
        print(f"Preloading model '{preload}' with profile '{profile}' (backend={backend})...", flush=True)
        preload_key = preload
        p_candidate = Path(preload)
        if rt.registry.get_model(preload_key) is None and p_candidate.exists():
            alias = p_candidate.stem
            existing = rt.registry.get_model(alias)
            if existing is None:
                try:
                    rt.registry.register_model(str(p_candidate), alias=alias)
                except Exception:
                    # Already registered under another alias by canonical_path
                    for m in rt.registry.list_models():
                        if Path(m.canonical_path).resolve() == p_candidate.resolve():
                            alias = m.alias or m.model_id
                            break
            preload_key = alias
        lm = rt.load_model(preload_key)
        print(f"Preloaded '{lm.alias}' on {lm.device} in {lm.load_seconds:.2f}s", flush=True)
    root = dashboard_root or DEFAULT_ROOT
    server = UnifiedAtlasServer((host, port), rt, root)
    print(f"Whisper ATLAS v2.0 Pure Silicon listening on http://{host}:{port} (profile={profile}, backend={backend})")
    print(f"  Dashboard : http://{host}:{port}/")
    print(f"  OpenAI API: http://{host}:{port}/v1/chat/completions")
    print(f"  Ollama API: http://{host}:{port}/api/tags")
    print(f"  GPUs API  : http://{host}:{port}/v1/system/gpus")
    print(f"  Backends  : http://{host}:{port}/v1/silicon/backends")
    print(f"  Registry  : {rt.db_path}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Whisper ATLAS...")
    finally:
        for m in list(rt._loaded.keys()):
            rt.unload_model(m)
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="atlas serve", description="Start the unified Whisper ATLAS v2.0 Pure Silicon server")
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--db", default=None, help="Path to SQLite model registry")
    p.add_argument("--profile", choices=["default", "swarm"], default="default", help="Execution profile (swarm = 5 parallel slots, 160K ctx)")
    p.add_argument("--preload", default=None, help="Model alias or file path to preload on startup")
    p.add_argument("--backend", choices=["auto", "silicon", "cuda", "wgpu", "vulkan", "dx12", "metal", "hip", "cpu"], default="auto", help="Compute backend preference")
    p.add_argument("--gpu-adapter", default=None, help="GPU adapter index or vendor filter (e.g. 0, nvidia, intel, amd, apple)")
    ns = p.parse_args(argv)
    run_server(
        host=ns.host,
        port=ns.port,
        db_path=ns.db,
        profile=ns.profile,
        preload=ns.preload,
        backend=ns.backend,
        gpu_adapter=ns.gpu_adapter,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
