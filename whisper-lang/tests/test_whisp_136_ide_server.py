"""WHISP-136 acceptance: IDE backend serves CLI/LSP checks and APEX bridge over HTTP."""
import http.client
import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ide.server import create_server  # noqa: E402


class FakeApex:
    name = "fake-apex"

    def generate(self, model, messages, **kw):
        class R:
            content = "apex-answer"
        return R()


@pytest.fixture()
def server():
    srv = create_server("127.0.0.1", 0, apex_provider=FakeApex())
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown(); srv.server_close(); t.join(5)


@pytest.fixture()
def plain_server():
    srv = create_server("127.0.0.1", 0, max_body=64)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown(); srv.server_close(); t.join(5)


def call(srv, method, path, body=None):
    conn = http.client.HTTPConnection(srv.server_address[0], srv.server_address[1], timeout=30)
    try:
        payload = json.dumps(body) if body is not None else None
        headers = {"Content-Type": "application/json"} if payload else {}
        conn.request(method, path, payload, headers)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, json.loads(raw) if raw else {}
    finally:
        conn.close()


def test_health_and_loopback(server):
    assert server.server_address[0] == "127.0.0.1"
    st, body = call(server, "GET", "/health")
    assert st == 200 and body["ok"] is True and body["loopback"] is True


def test_check_run_format_lint_endpoints(server):
    st, body = call(server, "POST", "/api/check", {"source": "let x = 40 + 2\nprint(x)\n"})
    assert st == 200 and body["ok"] is True and body["errors"] == []
    st, body = call(server, "POST", "/api/check", {"source": "let x = (1 +\n"})
    assert st == 200 and body["ok"] is False and body["errors"]
    st, body = call(server, "POST", "/api/run", {"source": "let x = 40 + 2\nprint(x)\n"})
    assert st == 200 and body["ok"] is True and body["output"] == ["42"]
    st, body = call(server, "POST", "/api/run", {"source": "print(undefined_name)\n"})
    assert st == 200 and body["ok"] is False and body["error"]
    st, body = call(server, "POST", "/api/format", {"source": "fn main():   \nprint(1)"})
    assert st == 200 and "    print(1)" in body["formatted"]
    st, body = call(server, "POST", "/api/lint", {"source": "\tlet x = 1\n"})
    assert st == 200 and body["ok"] is False
    assert any(f["severity"] == "error" for f in body["findings"])


def test_build_endpoint_artifact_runs(server, tmp_path):
    import subprocess
    st, body = call(server, "POST", "/api/build",
                    {"source": "let x = 6 * 7\nprint(x)\n"})
    assert st == 200 and body["ok"] is True
    artifact = tmp_path / "built.py"
    artifact.write_text(body["artifact"], encoding="utf-8")
    run = subprocess.run([sys.executable, str(artifact)], capture_output=True, text=True,
                         timeout=60, stdin=subprocess.DEVNULL)
    assert run.returncode == 0 and run.stdout.strip() == "42"


def test_lsp_capabilities_and_apex_bridge(server):
    st, body = call(server, "GET", "/api/lsp/capabilities")
    assert st == 200 and body["capabilities"]["textDocumentSync"] == 1
    st, body = call(server, "POST", "/api/apex/chat",
                    {"messages": [{"role": "user", "content": "hi"}]})
    assert st == 200 and body["content"] == "apex-answer" and body["provider"] == "fake-apex"


def test_apex_unconfigured_is_structured_503(plain_server):
    st, body = call(plain_server, "POST", "/api/apex/chat",
                    {"messages": [{"role": "user", "content": "hi"}]})
    assert st == 503 and body["error"]["code"] == "APEX_NOT_CONFIGURED"


def test_errors_unknown_route_bad_json_and_oversize(plain_server):
    st, body = call(plain_server, "GET", "/nope")
    assert st == 404 and body["error"]["code"] == "NOT_FOUND"
    st, body = call(plain_server, "POST", "/api/check", {"nope": 1})
    assert st == 400
    # Body over the 64-byte cap used by this fixture server.
    st, body = call(plain_server, "POST", "/api/check", {"source": "let x = 1\n" * 30})
    assert st == 413 and body["error"]["code"] == "BODY_TOO_LARGE"


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: IDE backend serves CLI checks + APEX bridge over loopback HTTP, errors structured")
        print("WHISP-136 PASS: Whisper IDE local backend server (CLI/LSP/APEX bridge)")
    raise SystemExit(rc)
