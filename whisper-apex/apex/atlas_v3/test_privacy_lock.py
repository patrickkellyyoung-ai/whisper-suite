"""Network-isolation verification for the privacy lock (APEX2-088-R2).

Real stdlib clients (urllib, http.client, raw sockets) are driven through the
privacy lock's network fence. Nothing here reaches the internet: every
non-loopback target is refused before a packet is sent, and loopback targets
use a local HTTP server. A child process with the fence installed is also
checked, to show the lock holds across a process boundary.

Run directly: python test_privacy_lock.py  (prints APEX2-088-R2 PASS on success)
"""

import http.client
import socket
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from apex.atlas_v3.privacy_lock import PrivacyLock, PrivacyLockError  # noqa: E402

REMOTE = "203.0.113.9"  # RFC 5737 documentation range, never routed


@pytest.fixture
def local_http():
    """A real HTTP server on loopback that answers 200."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = b"local-ok"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/"
    srv.shutdown()
    srv.server_close()


def test_urllib_to_remote_is_refused_under_lock():
    lock = PrivacyLock(locked=True)
    with lock.network_fence():
        with pytest.raises(PrivacyLockError):
            urllib.request.urlopen(f"http://{REMOTE}/v1/chat", timeout=2)
    assert f"create_connection:{REMOTE}" in lock.blocked_attempts


def test_http_client_to_remote_is_refused_under_lock():
    lock = PrivacyLock(locked=True)
    with lock.network_fence():
        conn = http.client.HTTPSConnection(REMOTE, timeout=2)
        with pytest.raises(PrivacyLockError):
            conn.request("POST", "/v1/messages", body=b"{}")
    assert lock.blocked_attempts


def test_urllib_to_loopback_works_under_lock(local_http):
    lock = PrivacyLock(locked=True)
    with lock.network_fence():
        with urllib.request.urlopen(local_http, timeout=5) as resp:
            assert resp.read() == b"local-ok"
    assert lock.blocked_attempts == []


def test_lock_refuses_remote_then_allows_after_unlock(local_http):
    lock = PrivacyLock(locked=True)
    with lock.network_fence():
        with pytest.raises(PrivacyLockError):
            urllib.request.urlopen(f"http://{REMOTE}/", timeout=2)
        lock.unlock()
        with urllib.request.urlopen(local_http, timeout=5) as resp:
            assert resp.status == 200


def test_guarded_cloud_function_and_fence_agree():
    lock = PrivacyLock(locked=True)

    @lock.guard
    def send_to_cloud(text):
        urllib.request.urlopen(f"http://{REMOTE}/", timeout=2)
        return "sent"

    with lock.network_fence():
        with pytest.raises(PrivacyLockError) as e:
            send_to_cloud("private")
    assert e.value.code == "privacy_locked"
    assert lock.blocked_attempts == ["call:send_to_cloud"]


def test_raw_socket_to_remote_is_refused_under_lock():
    lock = PrivacyLock(locked=True)
    with lock.network_fence():
        s = socket.socket()
        try:
            with pytest.raises(PrivacyLockError):
                s.connect((REMOTE, 80))
        finally:
            s.close()


def test_child_process_under_lock_cannot_reach_remote(tmp_path):
    """The lock holds across a process boundary: a child with the fence installed is refused."""
    child = tmp_path / "child_check.py"
    child.write_text(
        "import sys, urllib.request\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from apex.atlas_v3.privacy_lock import PrivacyLock, PrivacyLockError\n"
        "lock = PrivacyLock(locked=True)\n"
        "with lock.network_fence():\n"
        "    try:\n"
        f"        urllib.request.urlopen('http://{REMOTE}/', timeout=2)\n"
        "        print('LEAKED')\n"
        "    except PrivacyLockError as e:\n"
        "        print('BLOCKED', e.code)\n",
        encoding="utf-8",
    )
    res = subprocess.run([sys.executable, "-I", str(child)], capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    assert "LEAKED" not in res.stdout
    assert "BLOCKED non_loopback_blocked" in res.stdout


def test_fence_is_removed_after_the_block():
    original = socket.create_connection
    lock = PrivacyLock(locked=True)
    with lock.network_fence():
        pass
    assert socket.create_connection is original
    with pytest.raises(OSError) as e:
        socket.create_connection(("127.0.0.1", 9), timeout=1)
    assert not isinstance(e.value, PrivacyLockError)


def main() -> int:
    """Run this file's tests and print the pass token only after pytest succeeds."""
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(Path(__file__).resolve())],
                         capture_output=True, text=True)
    print(res.stdout[-600:])
    if res.returncode != 0:
        print(res.stderr[-600:], file=sys.stderr)
        return 1
    print("APEX2-088-R2 PASS: privacy lock network isolation verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
