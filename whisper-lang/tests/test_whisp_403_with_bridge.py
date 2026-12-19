"""WHISP-403 acceptance: enter/exit semantics, suppression, async, managed()."""
import asyncio
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.py_with_bridge import (  # noqa: E402
    AsyncWhisperWith, WhisperWith, WithBridgeError, managed, open_context,
    run_with, suppress,
)


class Recorder:
    def __init__(self, name, events, suppress_exc=False):
        self.name, self.events, self.suppress_exc = name, events, suppress_exc

    def __enter__(self):
        self.events.append(f"enter:{self.name}")
        return f"value:{self.name}"

    def __exit__(self, exc_type, exc, tb):
        kind = exc_type.__name__ if exc_type else "ok"
        self.events.append(f"exit:{self.name}:{kind}")
        return self.suppress_exc


def test_enter_exit_state_machine():
    events = []
    w = WhisperWith(Recorder("a", events))
    assert w.state == "new"
    assert w.enter() == "value:a"
    assert w.state == "entered"
    with pytest.raises(WithBridgeError, match="cannot enter"):
        w.enter()  # double enter refused
    assert w.exit() is False
    assert w.state == "exited"
    with pytest.raises(WithBridgeError, match="cannot exit"):
        w.exit()  # double exit refused
    assert events == ["enter:a", "exit:a:ok"]


def test_python_with_syntax_and_factory():
    events = []
    with open_context(lambda: Recorder("f", events)) as value:
        assert value == "value:f"
    assert events == ["enter:f", "exit:f:ok"]
    with pytest.raises(WithBridgeError, match="not a context manager"):
        WhisperWith(object())
    with pytest.raises(WithBridgeError, match="not a context manager"):
        WhisperWith(lambda: 42)


def test_exception_passthrough_and_suppression():
    events = []
    w = WhisperWith(Recorder("x", events))
    w.enter()
    assert w.exit(ValueError("bad")) is False
    assert events[-1] == "exit:x:ValueError"

    events2 = []
    with pytest.raises(RuntimeError):
        with WhisperWith(Recorder("y", events2)):
            raise RuntimeError("nope")  # not suppressed: propagates
    assert events2 == ["enter:y", "exit:y:RuntimeError"]

    events3 = []
    with WhisperWith(Recorder("z", events3, suppress_exc=True)):
        raise RuntimeError("swallowed")  # suppressed by __exit__ returning True
    assert events3 == ["enter:z", "exit:z:RuntimeError"]


def test_run_with_and_suppress_helpers():
    events = []
    def body(v):
        events.append(v)
        return 42
    assert run_with(Recorder("r", events), body) == 42
    assert events == ["enter:r", "value:r", "exit:r:ok"]
    with suppress(ValueError, KeyError):
        raise ValueError("quiet")
    with pytest.raises(TypeError):
        with suppress(ValueError):
            raise TypeError("loud")
    with pytest.raises(WithBridgeError):
        with suppress("not-a-type"):  # type: ignore[arg-type]
            pass


def test_managed_multiple_and_partial_failure():
    events = []
    with managed(Recorder("a", events), Recorder("b", events)) as values:
        assert values == ["value:a", "value:b"]
    assert events == ["enter:a", "enter:b", "exit:b:ok", "exit:a:ok"]

    events2 = []
    class FailsToEnter:
        def __enter__(self):
            raise RuntimeError("cannot enter")
        def __exit__(self, *a):
            events2.append("should-not-exit")
    with pytest.raises(RuntimeError, match="cannot enter"):
        with managed(Recorder("a", events2), FailsToEnter()):
            pass
    # 'a' was entered, then unwound; the failing manager never exits.
    assert events2 == ["enter:a", "exit:a:ok"]


def test_real_resources_file_and_lock(tmp_path):
    target = tmp_path / "note.txt"
    with open_context(lambda: open(target, "w", encoding="utf-8")) as fh:
        fh.write("hello bridge")
    assert target.read_text(encoding="utf-8") == "hello bridge"
    lock = threading.Lock()
    with open_context(lock):
        assert lock.locked()
    assert not lock.locked()


class AsyncRecorder:
    def __init__(self, events):
        self.events = events

    async def __aenter__(self):
        self.events.append("aenter")
        return "async-value"

    async def __aexit__(self, exc_type, exc, tb):
        self.events.append(f"aexit:{exc_type.__name__ if exc_type else 'ok'}")
        return exc_type is ValueError  # suppress ValueErrors only


def test_async_bridge():
    events = []

    async def main():
        aw = AsyncWhisperWith(AsyncRecorder(events))
        assert await aw.enter() == "async-value"
        with pytest.raises(WithBridgeError):
            await aw.enter()
        suppressed = await aw.exit(ValueError("bad"))
        assert suppressed is True
        async with AsyncWhisperWith(AsyncRecorder(events)) as value:
            assert value == "async-value"
            raise ValueError("swallowed")
        return events

    result = asyncio.run(main())
    assert result[:2] == ["aenter", "aexit:ValueError"]
    with pytest.raises(WithBridgeError, match="async context manager"):
        AsyncWhisperWith(Recorder("s", []))


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: enter/exit state machine, suppression, managed unwind, async bridge")
        print("WHISP-403 PASS: Python context manager (`with py_obj:`) bridge in Whisper")
    raise SystemExit(rc)
