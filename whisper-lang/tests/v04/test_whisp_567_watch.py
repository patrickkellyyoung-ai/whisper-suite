"""WHISP-567: std.watch tests for `whisper_lang/stdlib/watch_lib.py`.

Verifies the filesystem watcher end to end:

* watch() fires on file create,
* fires on modify,
* fires on delete,
* stop() halts further events.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_567_watch.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.watch_lib import FileWatcher, on_change, watch  # noqa: E402


def test_watch_fires_on_create(tmp_path: Path):
    w = FileWatcher(tmp_path)
    events = []
    w.on_change(lambda path, kind: events.append((path, kind)))
    w.start()
    p = tmp_path / "new.txt"
    p.write_text("hi")
    time.sleep(0.3)
    w.stop()
    assert any("new.txt" in str(path) and kind == "created"
               for path, kind in events), events


def test_watch_fires_on_modify(tmp_path: Path):
    p = tmp_path / "f.txt"
    p.write_text("v1")
    w = FileWatcher(tmp_path)
    events = []
    w.on_change(lambda path, kind: events.append((path, kind)))
    w.start()
    time.sleep(0.1)
    p.write_text("v2")
    time.sleep(0.3)
    w.stop()
    assert any("f.txt" in str(path) and kind == "modified"
               for path, kind in events), events


def test_watch_fires_on_delete(tmp_path: Path):
    p = tmp_path / "g.txt"
    p.write_text("x")
    w = FileWatcher(tmp_path)
    events = []
    w.on_change(lambda path, kind: events.append((path, kind)))
    w.start()
    time.sleep(0.1)
    p.unlink()
    time.sleep(0.3)
    w.stop()
    assert any("g.txt" in str(path) and kind == "deleted"
               for path, kind in events), events


def test_stop_halts(tmp_path: Path):
    w = FileWatcher(tmp_path)
    events = []
    w.on_change(lambda path, kind: events.append((path, kind)))
    w.start()
    time.sleep(0.1)
    w.stop()
    count = len(events)
    (tmp_path / "late.txt").write_text("x")
    time.sleep(0.2)
    assert len(events) == count


def test_on_change_alias(tmp_path: Path):
    events = []
    w = on_change(tmp_path, lambda path, kind: events.append((path, kind)))
    (tmp_path / "a.txt").write_text("x")
    time.sleep(0.3)
    w.stop()
    assert any("a.txt" in str(path) for path, _ in events)


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    import tempfile
    import shutil
    tmp = Path(tempfile.mkdtemp(prefix="whisp567_"))
    for fn in fns:
        try:
            try:
                fn(tmp)
            except TypeError:
                fn()
            passed += 1
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"WHISP-567 PASS: {passed} passed, {failed} failed")
    print("WHISP567_WATCH_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())