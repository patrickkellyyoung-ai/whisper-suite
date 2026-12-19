"""Tests for APEX2-085-R2: offline-only privacy lock (hard-blocks cloud calls).

No test reaches the real internet. Non-loopback connections are refused by the
fence before any packet is sent. Loopback tests use a local listener.
"""

import socket
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apex.atlas_v3.privacy_lock import (  # noqa: E402
    ERR_LOCKED,
    ERR_NON_LOOPBACK,
    PrivacyLock,
    PrivacyLockError,
    default_lock,
    is_loopback,
)

TEST_NET = "203.0.113.7"  # RFC 5737 documentation range; fence must refuse before sending


@pytest.fixture
def loopback_server():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]
    accepted = []

    def accept_loop():
        srv.settimeout(5)
        try:
            while True:
                conn, _ = srv.accept()
                accepted.append(conn)
                conn.close()
        except OSError:
            pass

    t = threading.Thread(target=accept_loop, daemon=True)
    t.start()
    yield port
    srv.close()


def test_default_lock_starts_locked():
    assert default_lock().locked is True


def test_new_lock_defaults_to_locked_when_asked():
    assert PrivacyLock().locked is True
    assert PrivacyLock(locked=False).locked is False


@pytest.mark.parametrize("host,expected", [
    ("127.0.0.1", True),
    ("127.10.20.30", True),
    ("::1", True),
    ("localhost", True),
    ("LOCALHOST", True),
    ("::ffff:127.0.0.1", True),  # IPv4-mapped loopback still reaches 127.0.0.1
    ("203.0.113.7", False),
    ("8.8.8.8", False),
    ("api.example.com", False),
    ("", False),
    (None, False),
    (b"127.0.0.1", True),
    (b"\xff\xfe", False),
    ("fe80::1%eth0", False),
])
def test_is_loopback_classification(host, expected):
    assert is_loopback(host) is expected


def test_guard_refuses_while_locked_and_never_runs_the_function():
    lock = PrivacyLock(locked=True)
    ran = []

    @lock.guard
    def cloud_call(payload):
        ran.append(payload)
        return "remote"

    with pytest.raises(PrivacyLockError) as e:
        cloud_call("secret")
    assert e.value.code == ERR_LOCKED
    assert ran == []
    assert lock.blocked_attempts == ["call:cloud_call"]


def test_guard_passes_through_when_unlocked():
    lock = PrivacyLock(locked=False)

    @lock.guard
    def cloud_call(x):
        return x * 2

    assert cloud_call(21) == 42


def test_guard_respects_runtime_lock_and_unlock():
    lock = PrivacyLock(locked=False)

    @lock.guard
    def f():
        return "ok"

    assert f() == "ok"
    lock.lock()
    with pytest.raises(PrivacyLockError):
        f()
    lock.unlock()
    assert f() == "ok"


def test_guard_preserves_function_name():
    lock = PrivacyLock(locked=False)

    @lock.guard
    def named():
        return 1

    assert named.__name__ == "named"


def test_fence_refuses_non_loopback_connection_while_locked():
    lock = PrivacyLock(locked=True)
    with lock.network_fence():
        with pytest.raises(PrivacyLockError) as e:
            socket.create_connection((TEST_NET, 443), timeout=1)
        assert e.value.code == ERR_NON_LOOPBACK
        with pytest.raises(PrivacyLockError):
            s = socket.socket()
            try:
                s.connect((TEST_NET, 443))
            finally:
                s.close()
    assert lock.blocked_attempts == [f"create_connection:{TEST_NET}", f"connect:{TEST_NET}"]


def test_fence_allows_loopback_while_locked(loopback_server):
    lock = PrivacyLock(locked=True)
    with lock.network_fence():
        s = socket.create_connection(("127.0.0.1", loopback_server), timeout=3)
        s.close()
    assert lock.blocked_attempts == []


def test_fence_is_transparent_when_unlocked(loopback_server):
    lock = PrivacyLock(locked=False)
    with lock.network_fence():
        s = socket.create_connection(("127.0.0.1", loopback_server), timeout=3)
        s.close()


def test_fence_restores_original_socket_functions_on_exit():
    original_connect = socket.socket.connect
    original_create = socket.create_connection
    lock = PrivacyLock(locked=True)
    with lock.network_fence():
        assert socket.socket.connect is not original_connect
    assert socket.socket.connect is original_connect
    assert socket.create_connection is original_create


def test_fence_restores_originals_even_when_the_body_raises():
    original_connect = socket.socket.connect
    lock = PrivacyLock(locked=True)
    with pytest.raises(RuntimeError):
        with lock.network_fence():
            raise RuntimeError("boom")
    assert socket.socket.connect is original_connect


def test_nested_fences_restore_only_at_outermost_exit():
    original_connect = socket.socket.connect
    lock = PrivacyLock(locked=True)
    with lock.network_fence():
        with lock.network_fence():
            assert socket.socket.connect is not original_connect
        assert socket.socket.connect is not original_connect
    assert socket.socket.connect is original_connect


def test_unlock_inside_fence_lets_connection_through(loopback_server):
    lock = PrivacyLock(locked=True)
    with lock.network_fence():
        lock.unlock()
        with pytest.raises(OSError) as e:
            # Port 9 on loopback with nothing listening: refused by the OS, not by the lock.
            socket.create_connection(("127.0.0.1", 9), timeout=1)
        assert not isinstance(e.value, PrivacyLockError)


def test_blocked_attempts_accumulate_and_copy_is_returned():
    lock = PrivacyLock(locked=True)

    @lock.guard
    def f():
        return 1

    for _ in range(3):
        with pytest.raises(PrivacyLockError):
            f()
    snapshot = lock.blocked_attempts
    snapshot.append("tampered")
    assert lock.blocked_attempts == ["call:f"] * 3
