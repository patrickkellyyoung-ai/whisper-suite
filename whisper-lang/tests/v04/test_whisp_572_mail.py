"""WHISP-572: std.mail tests for `whisper_lang/stdlib/mail_lib.py`.

Verifies the SMTP email sender & local test-sink end to end:

* start_sink() starts a real local SMTP server,
* send_local() delivers a message to the sink,
* the sink captures from/to/subject/body,
* send() returns False for an unreachable server.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_572_mail.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.mail_lib import (  # noqa: E402
    send, send_local, start_sink,
)


def test_sink_captures_message():
    sink = start_sink()
    try:
        ok = send_local("a@test.local", "b@test.local", "Subj", "Body text", sink=sink)
        assert ok
        assert len(sink.messages) == 1
        m = sink.messages[0]
        assert m.subject == "Subj"
        assert "Body text" in m.body
        assert "b@test.local" in m.to_addr
    finally:
        sink.stop()


def test_send_local_own_sink():
    ok = send_local("a@test.local", "b@test.local", "S", "B")
    assert ok


def test_send_unreachable_returns_false():
    # a port that is almost certainly closed
    assert send("a@x.local", "b@x.local", "S", "B", host="127.0.0.1", port=1) is False


def test_multiple_messages():
    sink = start_sink()
    try:
        send_local("a@t.local", "b@t.local", "one", "1", sink=sink)
        send_local("a@t.local", "b@t.local", "two", "2", sink=sink)
        assert len(sink.messages) == 2
        assert [m.subject for m in sink.messages] == ["one", "two"]
    finally:
        sink.stop()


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
    print(f"WHISP-572 PASS: {passed} passed, {failed} failed")
    print("WHISP572_MAIL_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())