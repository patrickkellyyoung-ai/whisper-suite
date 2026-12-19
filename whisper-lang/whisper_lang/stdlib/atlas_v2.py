"""WHISP-358: first-class ``std.atlas`` v2 -- discover, load, unload, stream, hardware.

Version 1 of this module (:mod:`whisper_lang.stdlib.atlas_client`) could do two
things: list models and ask for one reply.  v2 turns ATLAS into a managed local
resource: it finds model files on disk without a server, reports what the
machine actually has, tracks which models are resident, enforces a residency
budget before a load can blow up memory, and streams replies token by token.

Everything talks to the same local ATLAS HTTP API as v1 (default
``http://127.0.0.1:11435``) with the standard library only, so the module is
IDE-independent and adds no dependency.

```python
from whisper_lang.stdlib.atlas_v2 import Atlas

with Atlas() as atlas:
    print(atlas.hardware())
    for model in atlas.discover():
        print(model.name, model.size_bytes, model.quant)
    atlas.load(model.name)
    for token in atlas.stream("hello"):
        print(token.text, end="")
```

The surface
-----------
* :meth:`Atlas.discover` -- real directory scan for ``*.gguf``/``*.bin`` model
  files (plus the server's own catalogue when it is reachable), with sizes and
  quantisation inferred from the file name.
* :meth:`Atlas.hardware` -- CPU count, architecture, OS and real total/available
  RAM (Windows ``GlobalMemoryStatusEx``, Linux ``/proc/meminfo``).
* :meth:`Atlas.load` / :meth:`Atlas.unload` / :meth:`Atlas.unload_all` -- server
  round trips plus resident-model bookkeeping and a byte budget.
* :meth:`Atlas.stream` -- SSE token stream yielding :class:`Token` values, with
  ``error`` events turned into :class:`AtlasError`.
* :meth:`Atlas.ask` -- the whole reply, collected from the same stream.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

DEFAULT_BASE_URL = "http://127.0.0.1:11435"
MODEL_SUFFIXES: Tuple[str, ...] = (".gguf", ".bin", ".safetensors")
_QUANT_RE = re.compile(r"\.((?:iq|q)\d+[a-z0-9_]*|f16|f32|bf16)(?=\.|$)", re.IGNORECASE)


class AtlasError(RuntimeError):
    """Any ATLAS failure: unreachable server, unknown model, budget, bad stream."""


@dataclass(frozen=True)
class ModelFile:
    """A model that :meth:`Atlas.discover` found, on disk or on the server."""

    name: str
    size_bytes: int = 0
    path: Optional[str] = None
    quant: str = ""
    source: str = "disk"
    loaded: bool = False

    @property
    def size_mb(self) -> float:
        return round(self.size_bytes / (1024 * 1024), 2)


@dataclass(frozen=True)
class Hardware:
    """What this machine can run, as measured -- not guessed."""

    os_name: str
    arch: str
    cpu_count: int
    total_memory_bytes: Optional[int] = None
    available_memory_bytes: Optional[int] = None
    python: str = ""

    @property
    def total_memory_gb(self) -> Optional[float]:
        if self.total_memory_bytes is None:
            return None
        return round(self.total_memory_bytes / (1024 ** 3), 2)

    @property
    def available_memory_gb(self) -> Optional[float]:
        if self.available_memory_bytes is None:
            return None
        return round(self.available_memory_bytes / (1024 ** 3), 2)

    def as_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["total_memory_gb"] = self.total_memory_gb
        payload["available_memory_gb"] = self.available_memory_gb
        return payload


@dataclass(frozen=True)
class Loaded:
    """A model this handle has made resident."""

    name: str
    size_bytes: int = 0
    device: str = "cpu"
    loaded_at: float = 0.0


@dataclass(frozen=True)
class Token:
    """One streamed piece of a reply."""

    text: str
    index: int
    done: bool = False
    finish_reason: Optional[str] = None
    model: str = ""

    def __bool__(self) -> bool:
        return bool(self.text)


def _memory_windows() -> Tuple[Optional[int], Optional[int]]:
    class _MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(_MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
        return None, None
    return int(status.ullTotalPhys), int(status.ullAvailPhys)


def _memory_linux() -> Tuple[Optional[int], Optional[int]]:
    values: Dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                parts = rest.split()
                if parts and parts[0].isdigit():
                    values[key] = int(parts[0]) * 1024  # kB -> bytes
    except OSError:
        return None, None
    return values.get("MemTotal"), values.get("MemAvailable")


def detect_hardware() -> Hardware:
    """Measure this machine: OS, arch, CPU count and real memory figures."""
    total, available = None, None
    if sys.platform.startswith("win"):
        total, available = _memory_windows()
    elif sys.platform.startswith("linux"):
        total, available = _memory_linux()
    return Hardware(
        os_name=platform.system() or sys.platform,
        arch=platform.machine() or "unknown",
        cpu_count=os.cpu_count() or 1,
        total_memory_bytes=total,
        available_memory_bytes=available,
        python=platform.python_version(),
    )


def _infer_quant(filename: str) -> str:
    match = _QUANT_RE.search(filename)
    return match.group(1).lower() if match else ""


def _model_name(path: Path) -> str:
    """`llama-3.1-8b.q4_k_m.gguf` -> `llama-3.1-8b.q4_k_m` (extension dropped)."""
    for suffix in MODEL_SUFFIXES:
        if path.name.lower().endswith(suffix):
            return path.name[: -len(suffix)]
    return path.stem


def _looks_like_model(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in MODEL_SUFFIXES


def scan_models(directories: Iterable[os.PathLike[str] | str]) -> List[ModelFile]:
    """Scan directories for model files. Missing directories are skipped."""
    found: Dict[str, ModelFile] = {}
    for directory in directories:
        root = Path(directory).expanduser()
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not _looks_like_model(path):
                continue
            name = _model_name(path)
            if name in found:
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            found[name] = ModelFile(
                name=name,
                size_bytes=size,
                path=str(path),
                quant=_infer_quant(path.name),
                source="disk",
            )
    return sorted(found.values(), key=lambda model: model.name.lower())


class Atlas:
    """A managed handle on the local ATLAS model server.

    Parameters
    ----------
    base_url:
        ATLAS HTTP API root. The default is the local server v1 talks to.
    model_dirs:
        Directories :meth:`discover` scans. Defaults to ``$WHISPER_ATLAS_MODELS``
        plus ``./models`` and ``~/.whisper/models``.
    timeout:
        Seconds allowed for catalogue/load/unload calls and for connecting to a
        stream.
    max_resident_bytes:
        Optional ceiling on the summed size of resident models. ``None`` means
        no ceiling; :meth:`for_this_machine` derives one from available memory.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        *,
        model_dirs: Optional[Sequence[os.PathLike[str] | str]] = None,
        timeout: float = 10.0,
        max_resident_bytes: Optional[int] = None,
    ) -> None:
        if timeout <= 0:
            raise AtlasError(f"timeout must be positive, got {timeout}")
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.max_resident_bytes = max_resident_bytes
        self.model_dirs: List[str] = (
            [str(Path(d).expanduser()) for d in model_dirs]
            if model_dirs is not None
            else self._default_model_dirs()
        )
        self._loaded: Dict[str, Loaded] = {}

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _default_model_dirs() -> List[str]:
        dirs = [str(Path.cwd() / "models"), str(Path.home() / ".whisper" / "models")]
        env = os.environ.get("WHISPER_ATLAS_MODELS", "")
        if env:
            dirs.extend(part for part in env.split(os.pathsep) if part)
        return dirs

    @classmethod
    def for_this_machine(cls, **kwargs: Any) -> "Atlas":
        """Build a handle whose budget is 80% of this machine's available RAM."""
        hardware = detect_hardware()
        available = hardware.available_memory_bytes or hardware.total_memory_bytes
        kwargs.setdefault("max_resident_bytes", int(available * 0.8) if available else None)
        return cls(**kwargs)

    # ------------------------------------------------------------------- http
    def _request(self, path: str, payload: Optional[Dict[str, Any]] = None, method: str = "GET") -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:  # a real server answer, read it
            detail = exc.read().decode("utf-8", "replace")
            raise AtlasError(f"{method} {path} -> HTTP {exc.code}: {detail[:300]}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise AtlasError(f"ATLAS server unreachable at {self.base_url}: {exc}") from exc
        if not body.strip():
            return {}
        try:
            decoded = json.loads(body)
        except ValueError as exc:
            raise AtlasError(f"{method} {path} returned non-JSON: {body[:200]}") from exc
        if isinstance(decoded, dict) and decoded.get("error"):
            raise AtlasError(str(decoded["error"]))
        if not isinstance(decoded, dict):
            raise AtlasError(f"{method} {path} returned {type(decoded).__name__}, expected an object")
        return decoded

    def server_models(self) -> List[ModelFile]:
        """The server's own catalogue (raises :class:`AtlasError` if unreachable)."""
        payload = self._request("/api/models")
        models = payload.get("models", [])
        if not isinstance(models, list):
            raise AtlasError("server model catalogue is not a list")
        result: List[ModelFile] = []
        for entry in models:
            if not isinstance(entry, dict) or not entry.get("name"):
                continue
            result.append(
                ModelFile(
                    name=str(entry["name"]),
                    size_bytes=int(entry.get("size_bytes") or 0),
                    quant=str(entry.get("quant") or ""),
                    source="server",
                    loaded=bool(entry.get("loaded")),
                )
            )
        return result

    # -------------------------------------------------------------- discovery
    def discover(self, *, refresh: bool = True, include_server: bool = True) -> List[ModelFile]:
        """Every model available, from disk and (if reachable) the server.

        A disk model always wins over the same name from the server, and models
        that are resident right now are flagged ``loaded``.
        """
        if not refresh:
            return list(self._discovered_cache)
        models: Dict[str, ModelFile] = {}
        for model in scan_models(self.model_dirs):
            models[model.name] = model
        if include_server:
            try:
                for model in self.server_models():
                    existing = models.get(model.name)
                    if existing is None:
                        models[model.name] = model
                    elif model.size_bytes and not existing.size_bytes:
                        models[model.name] = ModelFile(
                            name=existing.name,
                            size_bytes=model.size_bytes,
                            path=existing.path,
                            quant=existing.quant or model.quant,
                            source=existing.source,
                            loaded=model.loaded,
                        )
            except AtlasError:
                pass  # offline is a normal state: the disk scan still counts
        self._discovered_cache = sorted(models.values(), key=lambda model: model.name.lower())
        self._loaded_from_server = {m.name for m in models.values() if m.loaded}
        return list(self._discovered_cache)

    def _catalog(self) -> Dict[str, ModelFile]:
        if not getattr(self, "_discovered_cache", None):
            self.discover()
        return {model.name: model for model in self._discovered_cache}

    # -------------------------------------------------------------- residency
    def hardware(self) -> Hardware:
        return detect_hardware()

    @property
    def resident_bytes(self) -> int:
        return sum(model.size_bytes for model in self._loaded.values())

    def loaded(self) -> List[str]:
        return sorted(self._loaded)

    def is_loaded(self, name: str) -> bool:
        return name in self._loaded

    def load(self, name: str, *, device: str = "cpu", force: bool = False) -> Loaded:
        """Make ``name`` resident, refusing to exceed the configured budget.

        Loading an already-resident model is a no-op that returns its record, so
        callers can be careless about it.
        """
        if not name:
            raise AtlasError("model name must not be empty")
        if name in self._loaded:
            return self._loaded[name]
        catalog = self._catalog()
        if catalog and name not in catalog:
            raise AtlasError(f"unknown model {name!r}; discover() found {sorted(catalog)}")
        size = catalog[name].size_bytes if name in catalog else 0
        if (
            self.max_resident_bytes is not None
            and not force
            and self.resident_bytes + size > self.max_resident_bytes
        ):
            raise AtlasError(
                f"loading {name!r} ({size} bytes) would exceed the "
                f"{self.max_resident_bytes}-byte residency budget "
                f"({self.resident_bytes} already resident); unload first or pass force=True"
            )
        payload = self._request("/api/load", {"model": name, "device": device}, method="POST")
        record = Loaded(
            name=name,
            size_bytes=int(payload.get("size_bytes") or size),
            device=str(payload.get("device") or device),
            loaded_at=time.time(),
        )
        self._loaded[name] = record
        return record

    def unload(self, name: str) -> int:
        """Unload ``name`` and return the number of bytes freed."""
        if name not in self._loaded:
            raise AtlasError(f"model {name!r} is not resident")
        self._request("/api/unload", {"model": name}, method="POST")
        record = self._loaded.pop(name)
        return record.size_bytes

    def unload_all(self) -> int:
        """Unload everything; keeps going if one unload fails so nothing leaks."""
        freed = 0
        first_error: Optional[AtlasError] = None
        for name in sorted(self._loaded):
            try:
                freed += self.unload(name)
            except AtlasError as exc:
                first_error = first_error or exc
        if first_error is not None:
            raise first_error
        return freed

    # --------------------------------------------------------------- streaming
    def _open_stream(self, prompt: str, model: Optional[str], options: Dict[str, Any]):
        payload = {"model": model or (self.loaded()[0] if self._loaded else "whisper-default"),
                   "messages": [{"role": "user", "content": prompt}], "stream": True}
        payload.update(options)
        request = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        try:
            return urllib.request.urlopen(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise AtlasError(f"stream rejected: HTTP {exc.code}: {detail[:300]}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise AtlasError(f"ATLAS server unreachable at {self.base_url}: {exc}") from exc

    def stream(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        on_token: Optional[Any] = None,
        **options: Any,
    ) -> Iterator[Token]:
        """Yield reply tokens as the server produces them.

        ``options`` are forwarded to the API (``max_tokens``, ``temperature``,
        ...). ``on_token`` is called with each :class:`Token` as it arrives.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise AtlasError("prompt must be a non-empty string")
        index = 0
        response = self._open_stream(prompt, model, options)
        try:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    raise AtlasError(f"unexpected stream line: {line[:120]}")
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    return
                try:
                    event = json.loads(data)
                except ValueError as exc:
                    raise AtlasError(f"malformed stream event: {data[:120]}") from exc
                if not isinstance(event, dict):
                    raise AtlasError(f"stream event is {type(event).__name__}, expected an object")
                if event.get("error"):
                    raise AtlasError(str(event["error"]))
                finish_reason = None
                text = event.get("text", "")
                if "choices" in event:
                    choices = event["choices"]
                    if not isinstance(choices, list) or not all(isinstance(choice, dict) for choice in choices):
                        raise AtlasError("malformed stream event choices")
                    primary = next((choice for choice in choices if choice.get("index", 0) == 0), None)
                    if primary is None:
                        continue
                    delta = primary.get("delta")
                    if not isinstance(delta, dict):
                        raise AtlasError("malformed stream event delta")
                    text = delta.get("content")
                    if text is not None and not isinstance(text, str):
                        raise AtlasError("malformed stream event delta content")
                    finish_reason = primary.get("finish_reason")
                    if text is None and not finish_reason:
                        continue
                if text or ("choices" not in event and not event.get("done")):
                    token = Token(text=str(text), index=index, model=str(event.get("model") or model or ""))
                    index += 1
                    if on_token is not None:
                        on_token(token)
                    yield token
                if finish_reason or event.get("done"):
                    token = Token(
                        text="",
                        index=index,
                        done=True,
                        finish_reason=str(finish_reason or event.get("finish_reason") or "stop"),
                        model=str(event.get("model") or model or ""),
                    )
                    if on_token is not None:
                        on_token(token)
                    yield token
                    return
            raise AtlasError("ATLAS stream ended before a completion marker")
        finally:
            response.close()

    def ask(self, prompt: str, *, model: Optional[str] = None, **options: Any) -> str:
        """Collect a streamed reply into one string."""
        return "".join(token.text for token in self.stream(prompt, model=model, **options))

    # ---------------------------------------------------------------- lifecycle
    def status(self) -> Dict[str, Any]:
        hardware = self.hardware()
        return {
            "base_url": self.base_url,
            "loaded": self.loaded(),
            "resident_bytes": self.resident_bytes,
            "max_resident_bytes": self.max_resident_bytes,
            "model_dirs": list(self.model_dirs),
            "hardware": hardware.as_dict(),
        }

    def __enter__(self) -> "Atlas":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        try:
            self.unload_all()
        except AtlasError:
            pass  # a server that vanished must not mask the caller's error

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Atlas(base_url={self.base_url!r}, loaded={self.loaded()!r})"


# ------------------------------------------------------------------ demo entry
def _demo_server():
    """A tiny real ATLAS server: catalogue, load/unload and an SSE stream."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # silence the demo
            pass

        def _json(self, payload, status=200):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/models":
                self._json({"models": [{"name": "demo-tiny", "size_bytes": 2048,
                                        "quant": "q4_k_m", "loaded": False}]})
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/load":
                self._json({"model": payload.get("model"), "device": payload.get("device", "cpu"),
                            "size_bytes": 2048})
            elif self.path == "/api/unload":
                self._json({"model": payload.get("model"), "freed": True})
            elif self.path == "/v1/chat/completions":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for piece in ("Hello", ", ", "ATLAS", "!"):
                    self.wfile.write(f"data: {json.dumps({'text': piece})}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(f"data: {json.dumps({'done': True, 'finish_reason': 'stop'})}\n\n".encode())
                self.wfile.flush()
                self.close_connection = True
            else:
                self._json({"error": "not found"}, 404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def main() -> int:
    """Run the real surface end to end against an in-process ATLAS server."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "demo-tiny.q4_k_m.gguf"
        model.write_bytes(b"\x00" * 2048)
        atlas = Atlas(base_url="http://127.0.0.1:1", model_dirs=[tmp], timeout=3)
        files = atlas.discover()
        assert [f.name for f in files] == ["demo-tiny.q4_k_m"], files
        assert files[0].size_bytes == 2048 and files[0].quant == "q4_k_m"
        print(f"offline discover: {files[0].name} {files[0].size_bytes}B quant={files[0].quant}")

    hardware = detect_hardware()
    print(f"hardware: {hardware.os_name} {hardware.arch} cpus={hardware.cpu_count} "
          f"ram={hardware.total_memory_gb}GB avail={hardware.available_memory_gb}GB")
    assert hardware.cpu_count >= 1

    server = _demo_server()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        with Atlas(base_url=base, model_dirs=[], timeout=5) as atlas:
            names = [m.name for m in atlas.discover()]
            assert names == ["demo-tiny"], names
            record = atlas.load("demo-tiny")
            assert atlas.is_loaded("demo-tiny") and record.size_bytes == 2048
            tokens = list(atlas.stream("say hi", model="demo-tiny", max_tokens=4))
            assert tokens[-1].done and tokens[-1].finish_reason == "stop"
            reply = "".join(t.text for t in tokens)
            assert reply == "Hello, ATLAS!", reply
            print(f"streamed: {reply!r} in {len(tokens)} tokens; resident={atlas.resident_bytes}B")
    finally:
        server.shutdown()
        server.server_close()

    print("WHISP-358 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
