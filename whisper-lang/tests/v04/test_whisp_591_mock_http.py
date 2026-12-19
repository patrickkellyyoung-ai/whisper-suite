"""Real loopback HTTP requests, bounded recording, and fixture lifecycle."""
import json
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from whisper_lang.stdlib.mock_http import MockHTTP, Response


def test_json_post_headers_query_and_unmatched():
    with MockHTTP() as server:
        server.route("GET", "/data", Response.json({"value": 42}))
        server.route("POST", "/echo", lambda request: Response(request.body, 201, (("X-Mock", "yes"),)))
        with urlopen(server.url + "/data?q=hello", timeout=2) as response:
            assert json.loads(response.read()) == {"value": 42}
        with urlopen(Request(server.url + "/echo", b"actual payload", method="POST"), timeout=2) as response:
            assert response.status == 201
            assert response.read() == b"actual payload"
            assert response.headers["X-Mock"] == "yes"
        with pytest.raises(HTTPError) as exc:
            urlopen(server.url + "/missing", timeout=2)
        assert exc.value.code == 404
        exc.value.close()
        assert [r.method for r in server.requests] == ["GET", "POST", "GET"]
        assert server.requests[0].target == "/data?q=hello"
        assert server.requests[1].body == b"actual payload"


def test_head_and_body_limits():
    with MockHTTP(max_body=3) as server:
        server.route("HEAD", "/x", Response(b"not sent"))
        with urlopen(Request(server.url + "/x", method="HEAD"), timeout=2) as response:
            assert response.read() == b""
            assert response.headers["Content-Length"] == "8"
        with pytest.raises(HTTPError) as exc:
            urlopen(Request(server.url + "/x", b"1234"), timeout=2)
        assert exc.value.code == 413
        exc.value.close()
        assert len(server.requests) == 1


def test_concurrent_real_requests_and_shutdown_on_exception():
    server = MockHTTP().route("GET", "/", Response(b"ok"))
    with pytest.raises(RuntimeError, match="application"):
        with server:
            address = server.url
            def fetch(_):
                with urlopen(address + "/", timeout=3) as response:
                    return response.read()
            with ThreadPoolExecutor(max_workers=4) as pool:
                assert list(pool.map(fetch, range(12))) == [b"ok"] * 12
            raise RuntimeError("application")
    assert len(server.requests) == 12
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", int(address.rsplit(":", 1)[1])), timeout=1)
    server.close()


def test_recording_cap_and_route_validation():
    with MockHTTP(max_requests=1).route("GET", "/", Response(b"ok")) as server:
        with urlopen(server.url, timeout=2) as response:
            assert response.read() == b"ok"
        with pytest.raises(HTTPError) as exc:
            urlopen(server.url, timeout=2)
        assert exc.value.code == 429
        exc.value.close()
        assert len(server.requests) == 1
        with pytest.raises(ValueError, match="duplicate"):
            server.route("GET", "/", Response())
        with pytest.raises(ValueError):
            server.route("GET", "/?q=x", Response())
        with pytest.raises(RuntimeError):
            server.start()
    with pytest.raises(ValueError):
        Response(headers=(("X-Unsafe", "a\r\nb"),))
    with pytest.raises(ValueError):
        Response(headers=(("Content-Length", "10"),))
    with pytest.raises(ValueError):
        MockHTTP(max_body=-1)


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-591 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
