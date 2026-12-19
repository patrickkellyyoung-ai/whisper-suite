import hashlib
import hmac
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.webhook_lib import SIGNATURE_HEADER, WebhookError, receive, send, sign, verify

KEY = b"public-local-test-key"


@pytest.fixture()
def receiver():
    events = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, payload, headers=None):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(200, {"ready": True})

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/reject":
                return self.reply(503, {"error": "temporarily unavailable"})
            if self.path == "/redirect":
                return self.reply(302, {"redirect": True}, {"Location": "/deliver"})
            if self.path == "/big":
                return self.reply(200, {"large": "x" * 1024})
            try:
                payload = receive(raw, self.headers.get(SIGNATURE_HEADER, ""), KEY)
            except WebhookError as error:
                return self.reply(401, {"error": error.code})
            events.append(payload)
            self.reply(201, {"accepted": True})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(url + "/health", timeout=3) as response:
            assert json.load(response)["ready"]
        yield url, events
    finally:
        server.shutdown()
        server.server_close()
        thread.join(3)
        assert not thread.is_alive()


def test_exact_wire_hmac_matches_independent_standard_library_and_utf8_payload():
    payload = {"event": "finished", "result": 6 * 7, "label": "caf\u00e9"}
    signed = sign(payload, KEY)
    expected = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert signed.body == expected
    assert signed.signature == "sha256=" + hmac.new(KEY, expected, hashlib.sha256).hexdigest()
    assert verify(signed.body, signed.signature, KEY)
    assert receive(signed.body, signed.signature, KEY) == payload
    payload["result"] = 0
    assert receive(signed.body, signed.signature, KEY)["result"] == 42


def test_tampered_body_and_wrong_key_fail_without_reformatting_json():
    signed = sign({"value": 42}, KEY)
    changed = signed.body.replace(b"42", b"43")
    assert not verify(changed, signed.signature, KEY)
    assert not verify(signed.body, signed.signature, b"different-public-test-key")
    with pytest.raises(WebhookError) as error:
        receive(changed, signed.signature, KEY)
    assert error.value.code == "SIGNATURE_MISMATCH"
    reformatted = json.dumps({"value": 42}).encode()
    assert reformatted != signed.body and not verify(reformatted, signed.signature, KEY)


def test_real_http_sender_and_receiver_deliver_authenticated_json(receiver):
    url, events = receiver
    response = send(url + "/deliver", {"task": "build", "answer": 6 * 7}, KEY)
    assert response.status == 201 and json.loads(response.body)["accepted"]
    assert events == [{"task": "build", "answer": 42}]


def test_actual_http_tampering_is_rejected_before_receiver_side_effects(receiver):
    url, events = receiver
    signed = sign({"answer": 42}, KEY)
    request = urllib.request.Request(url + "/deliver", data=signed.body.replace(b"42", b"43"),
                                     headers=signed.headers, method="POST")
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request, timeout=3)
    with error.value as response:
        assert response.code == 401
        assert json.load(response)["error"] == "SIGNATURE_MISMATCH"
    assert events == []


def test_http_failures_redirects_and_oversized_responses_are_not_success(receiver):
    url, events = receiver
    with pytest.raises(WebhookError) as error:
        send(url + "/reject", {"task": "build"}, KEY)
    assert error.value.code == "HTTP_ERROR" and error.value.status == 503
    assert json.loads(error.value.body)["error"] == "temporarily unavailable"
    with pytest.raises(WebhookError) as error:
        send(url + "/redirect", {"task": "build"}, KEY)
    assert error.value.code == "REDIRECT_REFUSED"
    assert events == []
    with pytest.raises(WebhookError) as error:
        send(url + "/big", {"task": "build"}, KEY, max_response_bytes=16)
    assert error.value.code == "RESPONSE_TOO_LARGE"


def test_malformed_signatures_json_and_invalid_inputs_fail_explicitly():
    signed = sign({"valid": 1}, KEY)
    for malformed in ("", "sha256=00", "sha1=" + "0" * 64):
        with pytest.raises(WebhookError) as error:
            verify(signed.body, malformed, KEY)
        assert error.value.code == "INVALID_SIGNATURE"
    with pytest.raises(WebhookError):
        sign({"value": float("nan")}, KEY)
    with pytest.raises(WebhookError):
        sign({"value": 1}, b"")
    with pytest.raises(WebhookError):
        sign({"value": "long"}, KEY, max_bytes=2)
    raw = b"invalid JSON"
    signature = "sha256=" + hmac.new(KEY, raw, hashlib.sha256).hexdigest()
    with pytest.raises(WebhookError) as error:
        receive(raw, signature, KEY)
    assert error.value.code == "INVALID_JSON"
    with pytest.raises(WebhookError):
        send("file:///not-an-http-endpoint", {"value": 1}, KEY)


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_334_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
