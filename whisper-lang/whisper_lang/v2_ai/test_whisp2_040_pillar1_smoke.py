import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
import wgpu

from whisper_lang.v2_ai.pillar1_smoke import run_app
from whisper_lang.v2_ai.wgsl_validator import WGSLValidationError


@pytest.fixture(scope="module")
def device():
    return wgpu.gpu.request_adapter_sync(power_preference="low-power").request_device_sync()


@pytest.fixture
def atlas(monkeypatch):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, payload))
            summary = "ATLAS observed " + payload["messages"][0]["content"].split(": ")[-1]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": summary}}]}).encode())

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    monkeypatch.setenv("WHISPER_ATLAS_URL", f"http://127.0.0.1:{server.server_port}")
    try:
        yield calls
    finally:
        server.shutdown()
        thread.join(timeout=3)
        server.server_close()


def test_real_gpu_result_flows_into_atlas_prompt(device, atlas):
    assert run_app(device, "tiny", [7, -3, 10, 4]) == "ATLAS observed 18"
    assert run_app(device, "tiny", [-70, 2, 1]) == "ATLAS observed -67"
    assert [path for path, _ in atlas] == ["/v1/chat/completions"] * 2
    assert all(payload["model"] == "tiny" and not payload["stream"] for _, payload in atlas)


def test_invalid_shader_prevents_atlas_request(device, atlas, tmp_path):
    program = Path(__file__).with_name("gpu_atlas_summary.wh").read_text(encoding="utf-8")
    invalid = tmp_path / "invalid.wh"
    invalid.write_text(program.replace("@workgroup_size(1)", "@workgroup_size(999999)"), encoding="utf-8")
    with pytest.raises(WGSLValidationError, match=r"(?i)workgroup"):
        run_app(device, "tiny", [5], path=invalid)
    assert atlas == []
