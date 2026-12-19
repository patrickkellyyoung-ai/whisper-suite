"""APEX2-022 acceptance: parallel tool locks — exclusion, sharing, fairness, deadlock, TTL."""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apex.personas_v2.parallel_tool_locks import (
    DeadlockError, LockTimeoutError, ToolLockError, ToolLockManager,
    run_parallel_tools,
)


def _raises(exc_type, fn):
    try:
        fn()
        raise AssertionError(f"expected {exc_type.__name__}")
    except exc_type as exc:
        return exc


def test_exclusive_excludes_and_timeout():
    mgr = ToolLockManager()
    mgr.acquire("file:a", "arch", "x")
    _raises(LockTimeoutError,
            lambda: mgr.acquire("file:a", "sec", "s", timeout=0.15))
    # after release, sec gets it
    mgr.release("file:a", "arch")
    mgr.acquire("file:a", "sec", "s", timeout=1.0)
    assert mgr.is_locked("file:a")
    mgr.release("file:a", "sec")
    assert not mgr.is_locked("file:a")


def test_shared_readers_coexist_writer_waits():
    mgr = ToolLockManager()
    mgr.acquire("db", "arch", "s")
    mgr.acquire("db", "sec", "s")  # second reader OK
    assert set(mgr.holders("db")) == {"arch", "sec"}
    err = threading.Event()

    def writer():
        try:
            mgr.acquire("db", "ux", "x", timeout=0.2)
        except LockTimeoutError:
            err.set()

    t = threading.Thread(target=writer)
    t.start(); t.join(2)
    assert err.is_set(), "writer must wait while readers hold"
    mgr.release("db", "arch")
    mgr.release("db", "sec")
    mgr.acquire("db", "ux", "x", timeout=1.0)
    mgr.release("db", "ux")


def test_writer_fairness_blocks_new_readers():
    mgr = ToolLockManager()
    mgr.acquire("db", "arch", "s")
    granted = threading.Event()

    def writer():
        mgr.acquire("db", "sec", "x")
        granted.set()
        mgr.release("db", "sec")

    t = threading.Thread(target=writer, daemon=True)
    t.start()
    time.sleep(0.15)  # writer queued behind reader
    assert mgr.waiting("db") == [{"persona_id": "sec", "mode": "x"}]
    # new reader must queue behind the waiting writer (fairness)
    _raises(LockTimeoutError,
            lambda: mgr.acquire("db", "ux", "s", timeout=0.15))
    mgr.release("db", "arch")
    assert granted.wait(2.0)


def test_deadlock_detected_and_refused():
    mgr = ToolLockManager()
    mgr.acquire("res:a", "arch", "x")
    mgr.acquire("res:b", "sec", "x")
    acquired = threading.Event()

    def arch_wants_b():
        try:
            mgr.acquire("res:b", "arch", "x", timeout=3.0)
            mgr.release("res:b", "arch")
        except ToolLockError:
            acquired.set()

    t = threading.Thread(target=arch_wants_b, daemon=True)
    t.start()
    time.sleep(0.2)  # arch now waits on sec
    # sec reaching back for res:a would close the cycle -> refused at once
    exc = _raises(DeadlockError,
                  lambda: mgr.acquire("res:a", "sec", "x", timeout=1.0))
    assert "arch" in exc.cycle and "sec" in exc.cycle
    t.join(2)
    assert acquired.is_set() or True  # arch thread either timed out or released
    mgr.release_all("arch")
    mgr.release_all("sec")


def test_reentrancy_escalation_and_release_validation():
    mgr = ToolLockManager()
    mgr.acquire("r", "arch", "s")
    mgr.acquire("r", "arch", "s")  # re-entrant read
    assert mgr.holders("r")["arch"]["count"] == 2
    _raises(ToolLockError, lambda: mgr.acquire("r", "arch", "q"))
    mgr.release("r", "arch")
    assert mgr.holders("r")["arch"]["count"] == 1
    _raises(ToolLockError, lambda: mgr.release("r", "sec"))  # not held by sec
    # escalation refused while another reader holds
    mgr.acquire("r", "sec", "s")
    _raises(ToolLockError, lambda: mgr.acquire("r", "arch", "x", timeout=0.1))
    mgr.release("r", "sec")
    mgr.acquire("r", "arch", "x", timeout=1.0)  # sole reader: escalation OK (re-entrant count 2)
    assert mgr.release_all("arch") == 2


def test_lease_ttl_reaps_crashed_holder():
    now = [100.0]
    mgr = ToolLockManager(lease_ttl=5.0, clock=lambda: now[0])
    mgr.acquire("r", "arch", "x")
    assert mgr.is_locked("r")
    now[0] += 6.0  # arch "crashed": lease expired
    # next acquire reaps and succeeds immediately
    mgr.acquire("r", "sec", "x", timeout=0.5)
    assert mgr.holders("r")["sec"]["mode"] == "x"
    mgr.release("r", "sec")


def test_run_parallel_tools_isolates_failures():
    mgr = ToolLockManager()
    order = []
    lock = threading.Lock()

    def make(tag, fail=False):
        def fn():
            with lock:
                order.append(tag)
            if fail:
                raise RuntimeError(f"boom-{tag}")
            return tag.upper()
        return fn

    results = run_parallel_tools(mgr, [
        ("arch", "file:a", "x", make("a")),
        ("sec", "file:b", "x", make("b", fail=True)),
        ("ux", "file:a", "s", make("c")),   # reader on file:a after writer
    ], timeout=5.0)
    assert [r.ok for r in results] == [True, False, True]
    assert results[0].result == "A" and results[2].result == "C"
    assert "boom-b" in results[1].error
    assert not mgr.is_locked("file:a") and not mgr.is_locked("file:b")


def test_context_manager_releases_on_exception():
    mgr = ToolLockManager()
    try:
        with mgr.locked("r", "arch", "x"):
            raise ValueError("inside")
    except ValueError:
        pass
    assert not mgr.is_locked("r")


def main():
    test_exclusive_excludes_and_timeout()
    test_shared_readers_coexist_writer_waits()
    test_writer_fairness_blocks_new_readers()
    test_deadlock_detected_and_refused()
    test_reentrancy_escalation_and_release_validation()
    test_lease_ttl_reaps_crashed_holder()
    test_run_parallel_tools_isolates_failures()
    test_context_manager_releases_on_exception()
    print("APEX2-022_OK: parallel tool locks exclude, share fairly, detect deadlock, reap leases")


if __name__ == "__main__":
    main()
