import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib import state_lib
from whisper_lang.stdlib.fs import Err, FsError
from whisper_lang.stdlib.state_lib import StateError, StateStore


def test_json_state_reopens_with_previous_good_backup_and_isolated_values(tmp_path):
    path = tmp_path / "state.json"
    store = StateStore(path)
    assert store.load() == {}
    value = {"counter": 1, "paths": ["one.py"]}
    store.save(value)
    value["paths"].append("mutated.py")
    store.update({"counter": 2})
    reopened = StateStore(path)
    assert reopened.load() == {"counter": 2, "paths": ["one.py"]}
    assert json.loads(reopened.backup_path.read_text(encoding="utf-8")) == {"counter": 1, "paths": ["one.py"]}
    loaded = reopened.load()
    loaded["paths"].append("read alias.py")
    assert reopened.load()["paths"] == ["one.py"]
    assert not list(tmp_path.glob(".atomic-*"))


def test_atomic_updates_across_real_threads_use_one_shared_file_lock(tmp_path):
    path = tmp_path / "threads.json"
    StateStore(path).save({"count": 0})

    def increment(_):
        return StateStore(path).update(lambda state: {"count": state["count"] + 1})

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(increment, range(32)))
    assert StateStore(path).load() == {"count": 32}
    assert sorted(item["count"] for item in results) == list(range(1, 33))


def test_real_independent_processes_cannot_lose_state_updates(tmp_path):
    path = tmp_path / "processes.json"
    StateStore(path).save({"count": 0})
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from whisper_lang.stdlib.state_lib import StateStore\n"
        "store = StateStore(sys.argv[1])\n"
        "for _ in range(8):\n"
        "    store.update(lambda state: {'count': state['count'] + 1})\n"
        "print('STATE_WORKER_OK')\n"
    )
    workers = [subprocess.Popen([sys.executable, "-I", "-c", code, str(path)],
                               cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
               for _ in range(4)]
    try:
        for worker in workers:
            out, err = worker.communicate(timeout=20)
            assert worker.returncode == 0 and "STATE_WORKER_OK" in out, err
        assert StateStore(path).load() == {"count": 32}
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.communicate(timeout=5)


def test_corruption_is_explicit_and_backup_restore_is_opt_in(tmp_path):
    store = StateStore(tmp_path / "restore.json")
    store.save({"version": 1})
    store.save({"version": 2})
    store.path.write_bytes(b"broken JSON")
    with pytest.raises(StateError) as error:
        store.load()
    assert error.value.code == "CORRUPT_STATE"
    with pytest.raises(StateError):
        store.save({"overwriting": "corrupt state"})
    assert store.path.read_bytes() == b"broken JSON"
    assert store.restore_backup() == {"version": 1}
    assert store.load() == {"version": 1}


def test_primary_write_failure_keeps_original_state_and_valid_backup(tmp_path, monkeypatch):
    store = StateStore(tmp_path / "failure.json")
    store.save({"value": "original"})
    real_write = state_lib.write_atomic

    def fail_primary(path, data):
        if path == store.path:
            return Err(FsError("EIO", "injected disk failure"))
        return real_write(path, data)

    monkeypatch.setattr(state_lib, "write_atomic", fail_primary)
    with pytest.raises(StateError) as error:
        store.save({"value": "lost"})
    assert error.value.code == "EIO"
    assert store.load() == {"value": "original"}
    assert json.loads(store.backup_path.read_text(encoding="utf-8")) == {"value": "original"}


def test_invalid_transform_or_exception_does_not_modify_primary_or_backup(tmp_path):
    store = StateStore(tmp_path / "invalid.json")
    store.save({"value": 1})
    store.save({"value": 2})
    before = store.path.read_bytes(), store.backup_path.read_bytes()
    for transform in (lambda _: None, lambda _: {"value": float("nan")}, lambda _: {"value": object()}):
        with pytest.raises(StateError):
            store.update(transform)
        assert (store.path.read_bytes(), store.backup_path.read_bytes()) == before
    failure = ValueError("guest transform failed")

    def fail(state):
        state["value"] = 99
        raise failure

    with pytest.raises(ValueError) as error:
        store.update(fail)
    assert error.value is failure
    assert store.load() == {"value": 2}


def test_size_limit_and_module_load_save_update(tmp_path):
    path = tmp_path / "module.json"
    state_lib.save(path, {"answer": 40})
    assert state_lib.update(path, lambda state: {"answer": state["answer"] + 2}) == {"answer": 42}
    assert state_lib.load(path) == {"answer": 42}
    tiny = StateStore(tmp_path / "tiny.json", max_bytes=16)
    with pytest.raises(StateError) as error:
        tiny.save({"long": "x" * 32})
    assert error.value.code == "STATE_TOO_LARGE" and not tiny.path.exists()


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_336_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
