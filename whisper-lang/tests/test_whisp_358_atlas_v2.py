"""WHISP-358 acceptance tests: std.atlas v2 (discover, load, unload, stream, hardware).

The client talks to a real ``ThreadingHTTPServer`` on localhost that speaks the
ATLAS API -- catalogue, load/unload and an SSE token stream -- so nothing here
is mocked at the client boundary.  Discovery is exercised against real files in
a temporary directory, and hardware figures come from the actual machine.
"""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from whisper_lang.stdlib.atlas_v2 import (  # noqa: E402
    Atlas,
    AtlasError,
    Hardware,
    Loaded,
    ModelFile,
    Token,
    _infer_quant,
    detect_hardware,
    scan_models,
)


# --------------------------------------------------------------------- server
class AtlasState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.models = {
            "tiny": {"size_bytes": 2048, "quant": "q4_k_m", "loaded": False},
            "big": {"size_bytes": 8 * 1024 * 1024, "quant": "f16", "loaded": False},
        }
        self.load_requests = []
        self.unload_requests = []
        self.streams = []
        self.stream_mode = "ok"     # ok | error_event | http_500 | malformed | hang
        self.load_error = None
        self.delay = 0.0


STATE = AtlasState()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _sse(self, payload):
        self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
        self.wfile.flush()

    def do_GET(self):
        if self.path == "/api/models":
            self._json({"models": [dict(name=name, **meta) for name, meta in STATE.models.items()]})
        else:
            self._json({"error": f"no route {self.path}"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/api/load":
            STATE.load_requests.append(payload)
            if STATE.load_error:
                self._json({"error": STATE.load_error}, 500)
                return
            meta = STATE.models.get(payload.get("model"), {})
            meta["loaded"] = True
            self._json({"model": payload.get("model"), "device": payload.get("device", "cpu"),
                        "size_bytes": meta.get("size_bytes", 0)})
        elif self.path == "/api/unload":
            STATE.unload_requests.append(payload)
            meta = STATE.models.get(payload.get("model"), {})
            meta["loaded"] = False
            self._json({"model": payload.get("model"), "freed": True})
        elif self.path == "/v1/chat/completions":
            STATE.streams.append(payload)
            if STATE.stream_mode == "http_500":
                self._json({"error": "model exploded"}, 500)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            if STATE.stream_mode == "malformed":
                self.wfile.write(b"data: {not json}\n\n")
                self.wfile.flush()
            elif STATE.stream_mode == "error_event":
                self._sse({"text": "partial"})
                self._sse({"error": "context window exceeded"})
            else:
                for piece in ("Hello", ", ", "ATLAS", "!"):
                    self._sse({"text": piece, "model": payload.get("model")})
                    if STATE.delay:
                        time.sleep(STATE.delay)
                self._sse({"done": True, "finish_reason": "stop"})
            self.close_connection = True
        else:
            self._json({"error": f"no route {self.path}"}, 404)


@pytest.fixture(scope="module")
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(autouse=True)
def fresh_state():
    STATE.reset()
    yield
    STATE.reset()


def make_models(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "llama-3-8b.q4_k_m.gguf").write_bytes(b"\x00" * 4096)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "whisper-small.f16.bin").write_bytes(b"\x01" * 1024)
    (tmp_path / "notes.txt").write_text("not a model")
    return tmp_path


def dead_url() -> str:
    return "http://127.0.0.1:1"


# ------------------------------------------------------------------ discovery
def test_discover_scans_disk_for_real_files(tmp_path):
    atlas = Atlas(base_url=dead_url(), model_dirs=[make_models(tmp_path)], timeout=1)

    files = atlas.discover()

    assert [f.name for f in files] == ["llama-3-8b.q4_k_m", "whisper-small.f16"]
    assert files[0].size_bytes == 4096 and files[0].size_mb == 0.0
    assert files[0].quant == "q4_k_m" and files[0].source == "disk"
    assert files[1].size_bytes == 1024 and files[1].quant == "f16"
    assert Path(files[0].path).is_file()


def test_scan_models_skips_missing_dirs_and_dedupes(tmp_path):
    first = make_models(tmp_path / "a")
    second = tmp_path / "b"
    second.mkdir()
    (second / "llama-3-8b.q4_k_m.gguf").write_bytes(b"\x00" * 99)

    files = scan_models([tmp_path / "missing", first, second])

    names = [f.name for f in files]
    assert names.count("llama-3-8b.q4_k_m") == 1
    assert dict((f.name, f.size_bytes) for f in files)["llama-3-8b.q4_k_m"] == 4096


def test_discover_merges_server_catalogue(server, tmp_path):
    (tmp_path / "tiny.gguf").write_bytes(b"\x00" * 10)
    atlas = Atlas(base_url=server, model_dirs=[tmp_path])

    files = {f.name: f for f in atlas.discover()}

    assert set(files) == {"tiny", "big"}, "disk model wins, server-only model added"
    assert files["tiny"].source == "disk"
    assert files["big"].source == "server" and files["big"].size_bytes == 8 * 1024 * 1024


def test_discover_without_a_server_still_works(tmp_path):
    atlas = Atlas(base_url=dead_url(), model_dirs=[make_models(tmp_path)], timeout=1)
    assert len(atlas.discover()) == 2


def test_default_model_dirs_include_env(tmp_path, monkeypatch):
    monkeypatch.setenv("WHISPER_ATLAS_MODELS", str(tmp_path))
    atlas = Atlas(base_url=dead_url())
    assert str(tmp_path) in atlas.model_dirs


def test_infer_quant_reads_the_filename():
    assert _infer_quant("m.q4_k_m.gguf") == "q4_k_m"
    assert _infer_quant("m.q8_0.gguf") == "q8_0"
    assert _infer_quant("m.f16.gguf") == "f16"
    assert _infer_quant("m.gguf") == ""


# ------------------------------------------------------------------- hardware
def test_hardware_reports_the_real_machine():
    hardware = detect_hardware()

    assert isinstance(hardware, Hardware)
    assert hardware.cpu_count >= 1
    assert hardware.os_name and hardware.arch
    assert hardware.python.count(".") == 2
    payload = hardware.as_dict()
    assert payload["cpu_count"] == hardware.cpu_count
    if hardware.total_memory_bytes is not None:
        assert hardware.total_memory_bytes > 0
        assert payload["total_memory_gb"] > 0
        assert 0 <= (hardware.available_memory_bytes or 0) <= hardware.total_memory_bytes


def test_for_this_machine_derives_a_budget(monkeypatch):
    monkeypatch.setattr(
        "whisper_lang.stdlib.atlas_v2.detect_hardware",
        lambda: Hardware(os_name="Test", arch="x86_64", cpu_count=2,
                         total_memory_bytes=8 * 1024 ** 3, available_memory_bytes=4 * 1024 ** 3),
    )
    atlas = Atlas.for_this_machine(base_url=dead_url())
    assert atlas.max_resident_bytes == int(4 * 1024 ** 3 * 0.8)


def test_atlas_rejects_a_non_positive_timeout():
    with pytest.raises(AtlasError, match="timeout must be positive"):
        Atlas(base_url=dead_url(), timeout=0)


# ---------------------------------------------------------------- residency
def test_load_is_a_real_server_round_trip(server, tmp_path):
    atlas = Atlas(base_url=server, model_dirs=[tmp_path])

    record = atlas.load("tiny", device="cuda")

    assert isinstance(record, Loaded)
    assert record.name == "tiny" and record.size_bytes == 2048 and record.device == "cuda"
    assert STATE.load_requests == [{"model": "tiny", "device": "cuda"}]
    assert atlas.is_loaded("tiny") and atlas.loaded() == ["tiny"]
    assert atlas.resident_bytes == 2048

    # Idempotent: a second load does not hit the server again.
    again = atlas.load("tiny")
    assert again is record and len(STATE.load_requests) == 1


def test_load_unknown_model_lists_what_was_found(server, tmp_path):
    atlas = Atlas(base_url=server, model_dirs=[tmp_path])
    atlas.discover()

    with pytest.raises(AtlasError, match="unknown model 'nope'"):
        atlas.load("nope")


def test_load_honours_the_residency_budget(server):
    atlas = Atlas(base_url=server, model_dirs=[], max_resident_bytes=4096)
    atlas.discover()

    atlas.load("tiny")  # 2048 of 4096
    with pytest.raises(AtlasError, match="would exceed the 4096-byte residency budget"):
        atlas.load("big")
    assert atlas.loaded() == ["tiny"]

    forced = atlas.load("big", force=True)
    assert forced.size_bytes == 8 * 1024 * 1024
    assert atlas.loaded() == ["big", "tiny"]


def test_load_surfaces_server_errors(server):
    STATE.load_error = "insufficient VRAM"
    atlas = Atlas(base_url=server, model_dirs=[])
    atlas.discover()

    with pytest.raises(AtlasError, match="insufficient VRAM"):
        atlas.load("tiny")
    assert atlas.loaded() == []


def test_unload_frees_bytes_and_clears_state(server):
    atlas = Atlas(base_url=server, model_dirs=[])
    atlas.discover()
    atlas.load("tiny")
    atlas.load("big")

    freed = atlas.unload("tiny")

    assert freed == 2048
    assert atlas.loaded() == ["big"]
    assert STATE.unload_requests[-1] == {"model": "tiny"}
    with pytest.raises(AtlasError, match="not resident"):
        atlas.unload("tiny")

    assert atlas.unload_all() == 8 * 1024 * 1024
    assert atlas.loaded() == [] and atlas.resident_bytes == 0


def test_context_manager_unloads_everything(server):
    with Atlas(base_url=server, model_dirs=[]) as atlas:
        atlas.discover()
        atlas.load("tiny")
        atlas.load("big")
        assert atlas.loaded() == ["big", "tiny"]
    assert [r["model"] for r in STATE.unload_requests] == ["big", "tiny"]


# ------------------------------------------------------------------ streaming
def test_stream_yields_tokens_in_order(server):
    atlas = Atlas(base_url=server, model_dirs=[])

    tokens = list(atlas.stream("say hi", model="tiny", max_tokens=4))

    assert [t.text for t in tokens] == ["Hello", ", ", "ATLAS", "!", ""]
    assert [t.index for t in tokens] == [0, 1, 2, 3, 4]
    assert tokens[-1].done and tokens[-1].finish_reason == "stop"
    assert not any(t.done for t in tokens[:-1])
    assert STATE.streams[0]["max_tokens"] == 4
    assert STATE.streams[0]["model"] == "tiny"
    assert STATE.streams[0]["messages"] == [{"role": "user", "content": "say hi"}]


def test_ask_collects_the_whole_reply(server):
    atlas = Atlas(base_url=server, model_dirs=[])
    assert atlas.ask("hello", model="tiny") == "Hello, ATLAS!"


def test_stream_calls_on_token_as_it_arrives(server):
    seen = []
    atlas = Atlas(base_url=server, model_dirs=[])
    tokens = list(atlas.stream("hi", model="tiny", on_token=seen.append))
    assert seen == tokens


def test_stream_error_event_raises_after_partial_output(server):
    STATE.stream_mode = "error_event"
    atlas = Atlas(base_url=server, model_dirs=[])
    collected = []

    with pytest.raises(AtlasError, match="context window exceeded"):
        for token in atlas.stream("hi", model="tiny"):
            collected.append(token.text)

    assert collected == ["partial"], "tokens before the error are still delivered"


def test_stream_http_error_raises(server):
    STATE.stream_mode = "http_500"
    atlas = Atlas(base_url=server, model_dirs=[])
    with pytest.raises(AtlasError, match="model exploded"):
        list(atlas.stream("hi", model="tiny"))


def test_stream_malformed_event_raises(server):
    STATE.stream_mode = "malformed"
    atlas = Atlas(base_url=server, model_dirs=[])
    with pytest.raises(AtlasError, match="malformed stream event"):
        list(atlas.stream("hi", model="tiny"))


def test_stream_validates_arguments(server):
    atlas = Atlas(base_url=server, model_dirs=[])
    with pytest.raises(AtlasError, match="non-empty string"):
        list(atlas.stream("   "))
    assert STATE.streams == [], "an invalid prompt never reaches the server"


def test_unreachable_server_raises_clear_error():
    atlas = Atlas(base_url=dead_url(), model_dirs=[], timeout=1)
    with pytest.raises(AtlasError, match="unreachable"):
        atlas.server_models()
    with pytest.raises(AtlasError, match="unreachable"):
        list(atlas.stream("hi"))


# ----------------------------------------------------------------- meta/state
def test_status_reports_residency_and_hardware(server):
    atlas = Atlas(base_url=server, model_dirs=[], max_resident_bytes=1024)
    atlas.discover()
    atlas.load("big", force=True)

    status = atlas.status()

    assert status["base_url"] == server
    assert status["loaded"] == ["big"]
    assert status["resident_bytes"] == 8 * 1024 * 1024
    assert status["max_resident_bytes"] == 1024
    assert status["hardware"]["cpu_count"] >= 1


def test_value_objects_are_small_and_immutable():
    token = Token(text="hi", index=0)
    assert token and token.done is False and token.finish_reason is None
    assert not Token(text="", index=1)
    model = ModelFile(name="m", size_bytes=1024 * 1024)
    assert model.size_mb == 1.0
    with pytest.raises(Exception):
        model.name = "other"
    assert repr(Atlas(base_url="http://x", model_dirs=[])).startswith("Atlas(")


if __name__ == "__main__":
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-358 PASS")
    raise SystemExit(code)
