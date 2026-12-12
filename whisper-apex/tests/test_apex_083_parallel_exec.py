"""APEX-083: independent DAG tasks run concurrently in isolated worker contexts.

Concurrency is proven with ``threading.Barrier``s *inside* the tasks: a barrier
for N parties only releases when N tasks are in flight at the same moment, so a
sequential executor cannot pass. Isolation is proven by having every task set a
``ContextVar``, a ``threading.local`` attribute, its ``ctx.state`` and a scratch
file, wait until all tasks are simultaneously alive, and then read them back.
"""
from __future__ import annotations

import contextvars
import os
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ApexError  # noqa: E402
from apex.planning.dag import TaskDag  # noqa: E402
from apex.planning.parallel_exec import (  # noqa: E402
    CANCELLED,
    COMPLETED,
    FAILED,
    SKIPPED,
    ParallelExecError,
    ParallelExecutor,
    WorkerContext,
)

CV: contextvars.ContextVar = contextvars.ContextVar("apex083_cv", default="unset")
TL = threading.local()


def make_dag(nodes, edges=()):
    dag = TaskDag()
    for n in nodes:
        dag.add_task(n)
    for before, after in edges:
        dag.add_dependency(before, after)
    return dag


class Meter:
    """Independent in-flight counter, so the executor's own peak figure is cross-checked."""

    def __init__(self) -> None:
        self.live = self.peak = 0
        self._lock = threading.Lock()

    def enter(self) -> None:
        with self._lock:
            self.live += 1
            self.peak = max(self.peak, self.live)

    def leave(self) -> None:
        with self._lock:
            self.live -= 1


# --- the acceptance: 3 independent tasks, concurrently, no state bleed -----------------------------

def test_three_independent_tasks_run_concurrently():
    gate, meter = threading.Barrier(3, timeout=5), Meter()

    def runner(ctx: WorkerContext):
        meter.enter()
        gate.wait()                      # only passes if all three tasks are running at this very moment
        time.sleep(0.05)
        meter.leave()
        return ctx.task_id.upper()

    report = ParallelExecutor(make_dag("abc"), runner, max_workers=3).run()
    assert report.ok and report.results() == {"a": "A", "b": "B", "c": "C"}
    assert report.peak_concurrency == meter.peak == 3
    outcomes = list(report.outcomes.values())
    assert len({o.thread_id for o in outcomes}) == 3 and threading.get_ident() not in {o.thread_id for o in outcomes}
    assert max(o.started for o in outcomes) < min(o.finished for o in outcomes)  # their lifetimes all overlap


def test_concurrency_is_real_wall_clock_time():
    def runner(ctx):
        time.sleep(0.3)

    report = ParallelExecutor(make_dag("abc"), runner, max_workers=3).run()
    assert report.ok and report.wall_seconds < 0.75  # three sequential 0.3 s sleeps would take >= 0.9 s


@pytest.mark.parametrize("round_", range(25))
def test_no_state_bleed_between_concurrent_tasks(round_):
    gate = threading.Barrier(3, timeout=5)
    workdirs = {}
    CV.set("main-thread-value")          # the caller's own context must not leak into tasks either

    def runner(ctx: WorkerContext):
        assert CV.get() == "unset", "task inherited a ContextVar value"
        assert not hasattr(TL, "owner"), "task saw another task's thread-local"
        CV.set(ctx.task_id)
        TL.owner = ctx.task_id
        ctx.state["owner"] = ctx.task_id
        (ctx.workdir / "mine.txt").write_text(ctx.task_id, encoding="utf-8")
        workdirs[ctx.task_id] = ctx.workdir
        gate.wait()                      # all three have written; now read everything back
        assert CV.get() == ctx.task_id and TL.owner == ctx.task_id
        assert ctx.state == {"owner": ctx.task_id}
        assert sorted(os.listdir(ctx.workdir)) == ["mine.txt"]
        assert (ctx.workdir / "mine.txt").read_text(encoding="utf-8") == ctx.task_id
        assert ctx.inputs == {}
        return ctx.task_id

    report = ParallelExecutor(make_dag(["t1", "t2", "t3"]), runner, max_workers=3).run()
    assert report.ok, {t: o.error for t, o in report.outcomes.items() if not o.ok}
    assert CV.get() == "main-thread-value" and not hasattr(TL, "owner")  # and nothing leaked back out
    assert len(set(workdirs.values())) == 3


def test_a_later_task_never_sees_what_an_earlier_one_left_behind():
    """One worker slot, back to back: a reused pooled thread would leak; a fresh thread per task cannot."""
    seen = []

    def runner(ctx: WorkerContext):
        seen.append((CV.get(), getattr(TL, "owner", None), dict(ctx.state)))
        CV.set(ctx.task_id)
        TL.owner = ctx.task_id
        ctx.state["leftover"] = ctx.task_id
        return ctx.task_id

    report = ParallelExecutor(make_dag("abc", [("a", "b"), ("b", "c")]), runner, max_workers=1).run()
    assert report.ok
    assert seen == [("unset", None, {})] * 3
    assert len({o.thread_id for o in report.outcomes.values()}) == 3


def test_dependency_results_are_isolated_deep_copies():
    gate = threading.Barrier(2, timeout=5)

    def producer(ctx):
        return {"items": [1, 2, 3], "meta": {"k": "v"}}

    def consumer(ctx):
        ctx.inputs["p"]["items"].append(ctx.task_id)   # each consumer scribbles on its own copy
        ctx.inputs["p"]["meta"]["k"] = ctx.task_id
        gate.wait()                                    # both have mutated, concurrently
        assert ctx.inputs["p"]["items"] == [1, 2, 3, ctx.task_id]
        assert ctx.inputs["p"]["meta"] == {"k": ctx.task_id}
        return ctx.inputs["p"]["items"]

    def auditor(ctx):
        return ctx.inputs

    runners = {"p": producer, "c1": consumer, "c2": consumer, "audit": auditor}
    dag = make_dag(runners, [("p", "c1"), ("p", "c2"), ("c1", "audit"), ("c2", "audit"), ("p", "audit")])
    report = ParallelExecutor(dag, runners, max_workers=2).run()
    assert report.ok
    assert report.outcomes["p"].result == {"items": [1, 2, 3], "meta": {"k": "v"}}   # the report's copy is untouched
    assert report.outcomes["audit"].result["p"] == {"items": [1, 2, 3], "meta": {"k": "v"}}
    assert report.outcomes["audit"].result["c1"] == [1, 2, 3, "c1"] and report.outcomes["audit"].result["c2"] == [1, 2, 3, "c2"]


# --- DAG order and scheduling ----------------------------------------------------------------------------

def test_dependencies_are_respected_and_siblings_overlap():
    gate = threading.Barrier(2, timeout=5)

    def runner(ctx):
        if ctx.task_id in ("b", "c"):
            gate.wait()                                # the two middle tasks must be concurrent with each other
        return sorted(ctx.inputs)

    dag = make_dag("abcd", [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")])
    report = ParallelExecutor(dag, runner, max_workers=4).run()
    o = report.outcomes
    assert report.ok and o["d"].result == ["b", "c"] and o["b"].result == ["a"] and o["a"].result == []
    assert o["b"].started >= o["a"].finished and o["c"].started >= o["a"].finished
    assert o["d"].started >= max(o["b"].finished, o["c"].finished)
    assert max(o["b"].started, o["c"].started) < min(o["b"].finished, o["c"].finished)
    assert report.peak_concurrency == 2


def test_scheduling_is_eager_not_layer_by_layer():
    """`fast2` is in a later layer than `slow`, yet must run while `slow` is still running."""
    release = threading.Event()

    def runner(ctx):
        if ctx.task_id == "slow":
            assert release.wait(5), "layer barrier: fast2 never got to run while slow was running"
        if ctx.task_id == "fast2":
            release.set()
        return ctx.task_id

    dag = make_dag(["slow", "slow2", "fast1", "fast2"], [("slow", "slow2"), ("fast1", "fast2")])
    layers = dag.layers()
    assert layers == [["fast1", "slow"], ["fast2", "slow2"]]
    report = ParallelExecutor(dag, runner, max_workers=2).run()
    assert report.ok and report.outcomes["fast2"].finished < report.outcomes["slow"].finished


def test_the_real_taskdag_layer_order_is_honoured():
    dag = make_dag("abcdefg", [("a", "c"), ("b", "c"), ("c", "d"), ("c", "e"), ("d", "f"), ("e", "f"), ("f", "g")])
    report = ParallelExecutor(dag, lambda ctx: None, max_workers=8).run()
    assert report.ok
    for k, layer in enumerate(dag.layers()):
        for later in dag.layers()[k + 1:]:
            for t in layer:
                for u in later:
                    if t in dag._preds[u]:           # a real dependency edge
                        assert report.outcomes[t].finished <= report.outcomes[u].started, (t, u)


def test_max_workers_bounds_concurrency():
    for limit in (1, 2, 3):
        meter, started = Meter(), []
        gate = threading.Barrier(limit, timeout=5) if limit > 1 else None

        def runner(ctx):
            meter.enter()
            started.append(ctx.task_id)
            if gate is not None and len(started) <= limit:
                gate.wait()                          # the first wave really does run `limit`-wide
            time.sleep(0.02)
            meter.leave()

        report = ParallelExecutor(make_dag([f"t{i}" for i in range(6)]), runner, max_workers=limit).run()
        assert report.ok and report.peak_concurrency == meter.peak == limit, limit
        if limit == 1:
            serial = sorted(report.outcomes.values(), key=lambda o: o.started)
            assert len(serial) == 6
            for earlier, later in zip(serial, serial[1:]):
                assert earlier.finished <= later.started     # max_workers=1 is strictly serial


# --- failures --------------------------------------------------------------------------------------------

def test_a_failure_skips_only_its_downstream_and_unrelated_branches_finish():
    def runner(ctx):
        if ctx.task_id == "boom":
            raise ValueError("kaboom")
        return ctx.task_id

    dag = make_dag(["boom", "after1", "after2", "ok1", "ok2", "mixed"],
                   [("boom", "after1"), ("after1", "after2"), ("ok1", "ok2"), ("boom", "mixed"), ("ok1", "mixed")])
    report = ParallelExecutor(dag, runner, max_workers=4).run()
    o = report.outcomes
    assert not report.ok
    assert (o["boom"].status, o["boom"].error_type) == (FAILED, "ValueError")
    assert "kaboom" in o["boom"].error and "ValueError" in o["boom"].traceback and "runner" in o["boom"].traceback
    assert report.by_status(SKIPPED) == ["after1", "after2", "mixed"]
    assert all("'boom'" in o[t].reason or "after1" in o[t].reason for t in ("after1", "after2", "mixed"))
    assert o["after2"].started is None and o["mixed"].worker_id is None      # never started
    assert report.by_status(COMPLETED) == ["ok1", "ok2"]


def test_fail_fast_cancels_everything_not_yet_started():
    def runner(ctx):
        if ctx.task_id == "a_fail":
            raise RuntimeError("first failure")
        return "done"

    dag = make_dag(["a_fail", "b", "c"])
    fast = ParallelExecutor(dag, runner, max_workers=1, fail_fast=True).run()
    assert fast.outcomes["a_fail"].status == FAILED
    assert fast.by_status(CANCELLED) == ["b", "c"] and "fail_fast" in fast.outcomes["b"].reason
    assert fast.outcomes["b"].started is None
    patient = ParallelExecutor(dag, runner, max_workers=1).run()
    assert patient.by_status(COMPLETED) == ["b", "c"]


def test_baseexception_in_a_task_is_recorded_not_a_hang():
    def runner(ctx):
        raise SystemExit(3)

    report = ParallelExecutor(make_dag(["x"]), runner).run()
    assert report.outcomes["x"].status == FAILED and report.outcomes["x"].error_type == "SystemExit"


def test_an_uncopyable_result_fails_its_consumer_with_a_clear_reason():
    runners = {"prod": lambda ctx: threading.Lock(), "cons": lambda ctx: "never", "down": lambda ctx: "never"}
    report = ParallelExecutor(make_dag(runners, [("prod", "cons"), ("cons", "down")]), runners).run()
    o = report.outcomes
    assert o["prod"].status == COMPLETED
    assert o["cons"].status == FAILED and o["cons"].error_type == "IsolationError" and "'prod'" in o["cons"].error
    assert o["down"].status == SKIPPED


# --- cancellation ---------------------------------------------------------------------------------------------

def test_cancel_stops_pending_tasks_and_signals_running_ones():
    both_started = threading.Barrier(3, timeout=5)  # t1, t2 and the test thread

    def runner(ctx):
        if ctx.task_id in ("t1", "t2"):
            both_started.wait()
            assert ctx.cancelled.wait(5), "cancel() never reached the running task"
            return "stopped"
        return "ran"

    executor = ParallelExecutor(make_dag(["t1", "t2", "t3"], [("t1", "t3")]), runner, max_workers=2)
    holder = {}
    runner_thread = threading.Thread(target=lambda: holder.setdefault("report", executor.run()))
    runner_thread.start()
    both_started.wait()
    executor.cancel("stop now")
    runner_thread.join(10)
    report = holder["report"]
    assert report.outcomes["t1"].result == report.outcomes["t2"].result == "stopped"
    assert report.outcomes["t3"].status == CANCELLED and report.outcomes["t3"].reason == "stop now"
    assert report.outcomes["t3"].started is None                 # it never started: cancelled while pending


def test_an_executor_can_run_again_with_clean_state_after_cancel():
    def runner(ctx):
        ctx.state.setdefault("runs", 0)
        ctx.state["runs"] += 1
        return (ctx.state["runs"], ctx.cancelled.is_set())

    executor = ParallelExecutor(make_dag(["only"]), runner)
    executor.cancel("before the first run")
    first, second = executor.run(), executor.run()
    assert first.results() == second.results() == {"only": (1, False)}  # run() clears the flag; state is per task


# --- working directories ----------------------------------------------------------------------------------------

def test_workdirs_are_unique_exist_during_the_run_and_are_removed_after():
    seen = {}

    def runner(ctx):
        assert ctx.workdir.is_dir() and not any(ctx.workdir.iterdir())
        seen[ctx.task_id] = ctx.workdir
        (ctx.workdir / "scratch.bin").write_bytes(b"x" * 100)

    report = ParallelExecutor(make_dag("abc"), runner).run()
    assert report.ok and len(set(seen.values())) == 3
    assert all(not p.exists() for p in seen.values()) and all(not p.parent.exists() for p in seen.values())


def test_a_caller_supplied_root_survives_and_cleanup_can_be_turned_off(tmp_path):
    root = tmp_path / "work"
    seen = {}

    def runner(ctx):
        seen[ctx.task_id] = ctx.workdir
        (ctx.workdir / "keep.txt").write_text(ctx.task_id, encoding="utf-8")

    ParallelExecutor(make_dag("ab"), runner, workdir_root=root).run()
    assert root.is_dir() and list(root.iterdir()) == []          # the caller's root stays; the task dirs are gone
    ParallelExecutor(make_dag("ab"), runner, workdir_root=root, cleanup_workdirs=False).run()
    kept = sorted(p.name for p in root.iterdir())
    assert len(kept) == 2 and all((root / name / "keep.txt").is_file() for name in kept)


def test_hostile_task_ids_cannot_escape_the_work_root(tmp_path):
    root = tmp_path / "work"
    names = ["../../evil", "a/b", "C:\\Windows\\x", "con:", "..", ".", "dup", "dup/"]
    seen = {}

    def runner(ctx):
        seen[ctx.task_id] = ctx.workdir.resolve()
        (ctx.workdir / "f").write_text("x", encoding="utf-8")

    ParallelExecutor(make_dag(names), runner, workdir_root=root).run()
    assert len(seen) == len(names) and len(set(seen.values())) == len(names)  # unique even when names sanitize alike
    assert all(p.parent == root.resolve() for p in seen.values())
    assert not (tmp_path.parent / "evil").exists() and not (tmp_path / "evil").exists()


# --- reporting and validation -----------------------------------------------------------------------------------------

def test_the_report_carries_timing_workers_and_logs():
    def runner(ctx):
        ctx.log(f"start {ctx.task_id}")
        time.sleep(0.05)
        ctx.log("end")
        return 1

    report = ParallelExecutor(make_dag("ab"), runner, max_workers=2).run()
    for t in "ab":
        o = report.outcomes[t]
        assert o.ok and o.duration >= 0.05 and o.started <= o.finished
        assert o.logs == [f"start {t}", "end"] and o.worker_id.startswith("worker-")
    assert report.outcomes["a"].worker_id != report.outcomes["b"].worker_id
    assert report.wall_seconds >= 0.05


def test_an_empty_dag_and_a_single_shared_runner():
    report = ParallelExecutor(TaskDag(), lambda ctx: 1).run()
    assert report.ok and report.outcomes == {} and report.peak_concurrency == 0
    assert ParallelExecutor(make_dag("abc"), lambda ctx: ctx.task_id).run().results() == {"a": "a", "b": "b", "c": "c"}


@pytest.mark.parametrize("bad", [0, -1, True, 2.5, "2", None])
def test_max_workers_must_be_a_positive_integer(bad):
    with pytest.raises(ParallelExecError) as exc:
        ParallelExecutor(make_dag("a"), lambda ctx: 1, max_workers=bad)
    assert exc.value.code == "CONFIG_INVALID" and isinstance(exc.value, ApexError)


def test_runner_mapping_must_match_the_dag_exactly():
    dag = make_dag("abc")
    with pytest.raises(ParallelExecError) as exc:
        ParallelExecutor(dag, {"a": lambda c: 1, "b": lambda c: 1})
    assert exc.value.code == "RUNNERS_MISMATCH" and "'c'" in exc.value.cause
    with pytest.raises(ParallelExecError) as exc:
        ParallelExecutor(dag, {"a": lambda c: 1, "b": lambda c: 1, "c": lambda c: 1, "zzz": lambda c: 1})
    assert exc.value.code == "RUNNERS_MISMATCH" and "zzz" in exc.value.cause
    with pytest.raises(ParallelExecError) as exc:
        ParallelExecutor(dag, {"a": lambda c: 1, "b": None, "c": lambda c: 1})
    assert exc.value.code == "CONFIG_INVALID"
    with pytest.raises(ParallelExecError):
        ParallelExecutor(dag, "not a runner")
    with pytest.raises(ParallelExecError) as exc:
        ParallelExecutor(object(), lambda c: 1)
    assert exc.value.code == "DAG_UNSUPPORTED"


def test_module_self_check_passes():
    from apex.planning import parallel_exec
    assert parallel_exec.main() == 0


if __name__ == "__main__":
    # The sealed runner executes a test *file* as `python file.py -v`, which is not pytest; this makes that
    # command run every test above instead of collecting nothing and passing vacuously.
    raise SystemExit(pytest.main([__file__, "-p", "no:cacheprovider", *sys.argv[1:]]))
