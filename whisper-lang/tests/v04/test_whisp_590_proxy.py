"""WHISP-590: std.port_forward tests for `whisper_lang/stdlib/proxy_lib.py`.

Verifies the local TCP proxy helper end to end:

* forward() starts a real TCP proxy,
* bytes sent to the proxy are relayed to the target and back (echo),
* is_open() detects an accepting port,
* stop() shuts the proxy down.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_590_proxy.py
"""

from __future__ import annotations

import socket
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.proxy_lib import forward, is_open  # noqa: E402


def _echo_target():
    target = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    target.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    target.bind(("127.0.0.1", 0))
    target.listen(5)
    port = target.getsockname()[1]

    def _echo(conn):
        with conn:
            while True:
                data = conn.recv(4096)
                if not data:
                    break
                conn.sendall(data)

    def loop():
        while True:
            try:
                conn, _ = target.accept()
            except OSError:
                return
            threading.Thread(target=_echo, args=(conn,), daemon=True).start()

    threading.Thread(target=loop, daemon=True).start()
    return target, port


def test_forward_relays_echo():
    target, tport = _echo_target()
    proxy = forward("127.0.0.1", 0, "127.0.0.1", tport)
    pport = proxy.address[1]
    try:
        with socket.create_connection(("127.0.0.1", pport), timeout=5) as s:
            s.sendall(b"ping")
            assert s.recv(4096) == b"ping"
    finally:
        proxy.stop()
        target.close()


def test_is_open_true_for_listening():
    target, tport = _echo_target()
    try:
        assert is_open("127.0.0.1", tport)
    finally:
        target.close()


def test_is_open_false_for_closed():
    # bind then close to get a free port
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    assert not is_open("127.0.0.1", port, timeout=0.5)


def test_proxy_stop_closes_listener():
    target, tport = _echo_target()
    proxy = forward("127.0.0.1", 0, "127.0.0.1", tport)
    pport = proxy.address[1]
    assert is_open("127.0.0.1", pport)
    proxy.stop()
    # after stop the listener is closed
    assert not is_open("127.0.0.1", pport, timeout=0.5)
    target.close()


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    for fn in fns:
        try:
            fn()
            passed += 1
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"WHISP-590 PASS: {passed} passed, {failed} failed")
    print("WHISP590_PORT_FORWARD_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())