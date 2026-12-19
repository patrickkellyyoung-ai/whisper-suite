import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.http_server import App, Err, Ok, request


def test_get_post_and_missing_route():
    app = App()
    app.get("/hello", lambda _body: "hello")
    app.post("/echo", lambda body: (201, body))
    running = app.serve()
    try:
        got = request("GET", running.base + "/hello")
        assert isinstance(got, Ok)
        assert got.status == 200
        assert got.text() == "hello"
        posted = request("POST", running.base + "/echo", b"ping")
        assert isinstance(posted, Ok)
        assert posted.status == 201
        assert posted.body == b"ping"
        missing = request("GET", running.base + "/nope")
        assert isinstance(missing, Ok)
        assert missing.status == 404
    finally:
        running.close()


def test_dead_port_is_a_network_error():
    result = request("GET", "http://127.0.0.1:1/")
    assert isinstance(result, Err)
    assert result.code == "network"
