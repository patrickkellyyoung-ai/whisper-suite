"""Dependency scheduling, actual parallel file work, failure cleanup and VM callbacks."""
import hashlib
import threading
import time

import pytest

from whisper_lang.stdlib import dag_exec
from whisper_lang.stdlib.dag_exec import DAG, DagError, Task, TaskFailure


def test_diamond_dependencies_receive_only_completed_direct_results():
    completed = []
    lock = threading.Lock()

    def seed(inputs):
        assert dict(inputs) == {}
        with lock:
            completed.append("seed")
        return 2

    def left(inputs):
        assert "seed" in completed and set(inputs) == {"seed"}
        with pytest.raises(TypeError):
            inputs["seed"] = 99
        return inputs["seed"] + 3

    tasks = {"seed": Task(seed), "left": Task(left, ("seed",)),
             "right": Task(lambda inputs: inputs["seed"] * 4, ("seed",)),
             "join": Task(lambda inputs: inputs["left"] + inputs["right"], ("left", "right"))}
    graph = DAG(tasks)
    tasks["seed"] = Task(lambda inputs: 900)
    assert graph.run(workers=2) == {"seed": 2, "left": 5, "right": 8, "join": 13}
    order = graph.topological_order()
    assert order.index("seed") < order.index("left") < order.index("join")
    assert order.index("seed") < order.index("right") < order.index("join")
    assert graph.run(workers=1)["join"] == 13


def test_real_parallel_disk_tasks_overlap_and_dependency_reads_exact_bytes(tmp_path):
    barrier = threading.Barrier(2)
    lock = threading.Lock()
    counts = {"active": 0, "peak": 0}

    def writer(name):
        def execute(inputs):
            with lock:
                counts["active"] += 1
                counts["peak"] = max(counts["peak"], counts["active"])
            try:
                barrier.wait(timeout=3)
                path = tmp_path / (name + ".txt")
                path.write_bytes((name + "\n").encode() * 200)
                return path
            finally:
                with lock:
                    counts["active"] -= 1
        return execute

    def read_files(inputs):
        return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()}

    results = dag_exec.run({"left": Task(writer("left")), "right": Task(writer("right")),
                            "digest": Task(read_files, ("left", "right"))}, workers=2)
    assert counts == {"active": 0, "peak": 2}
    assert results["digest"] == {
        name: hashlib.sha256((name + "\n").encode() * 200).hexdigest() for name in ("left", "right")}


def test_failure_keeps_original_cause_joins_running_work_and_blocks_new_tasks():
    started, failed, finished = threading.Event(), threading.Event(), threading.Event()
    forbidden = []
    original = ValueError("invalid build input")

    def fail(inputs):
        assert started.wait(timeout=3)
        failed.set()
        raise original

    def sibling(inputs):
        started.set()
        assert failed.wait(timeout=3)
        time.sleep(0.02)
        finished.set()
        return 7

    graph = DAG({"fail": Task(fail), "sibling": Task(sibling),
                 "dependent": Task(lambda inputs: forbidden.append("dependent"), ("fail",)),
                 "zz-pending": Task(lambda inputs: forbidden.append("pending"))})
    with pytest.raises(TaskFailure) as caught:
        graph.run(workers=2)
    assert caught.value.task == "fail" and caught.value.__cause__ is original
    assert finished.is_set() and forbidden == []


def test_invalid_graphs_never_run_callbacks_and_dependencies_are_owned():
    called = []
    function = lambda inputs: called.append("ran")
    graphs = [
        {"a": Task(function, ("missing",))},
        {"a": Task(function, ("b",)), "b": Task(function, ("a",))},
        {"a": Task(function, ("a",))},
        {"": Task(function)},
        {"a": function},
        {},
    ]
    for tasks in graphs:
        with pytest.raises(DagError):
            DAG(tasks)
    assert called == []
    with pytest.raises(DagError):
        Task(function, ("a", "a"))
    with pytest.raises(DagError):
        Task(function, "a")
    with pytest.raises(DagError):
        Task(123)
    dependencies = ["seed"]
    task = Task(lambda inputs: inputs["seed"] + 1, dependencies)
    dependencies.clear()
    assert dag_exec.run({"seed": Task(lambda inputs: 5), "next": task})["next"] == 6
    with pytest.raises(DagError):
        DAG({"a": Task(function), "b": Task(function)}, max_tasks=1)
    for workers in (0, True, 65):
        with pytest.raises(DagError):
            DAG({"a": Task(function)}).run(workers=workers)
    assert called == []


def test_worker_bound_and_all_ready_tasks_execute_once():
    lock = threading.Lock()
    barrier = threading.Barrier(2)
    active, peak = 0, 0
    seen = []

    def function(number):
        def execute(inputs):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                barrier.wait(timeout=3)
                with lock:
                    seen.append(number)
                return number * number
            finally:
                with lock:
                    active -= 1
        return execute

    graph = DAG({str(number): Task(function(number)) for number in range(6)})
    assert graph.run(workers=2) == {str(number): number * number for number in range(6)}
    assert sorted(seen) == list(range(6)) and peak == 2 and active == 0


def test_real_whisper_functions_execute_as_dag_callbacks():
    from whisper_lang.frontend.parser import parse_program
    from whisper_lang.vm.interpreter import WhisperInterpreter

    source = '''
fn produce(deps):
    return 7
fn consume(deps):
    return deps["source"] * 3
fn main(dag):
    let source = dag.Task(produce)
    let sink = dag.Task(consume, ["source"])
    let results = dag.run({"source": source, "sink": sink}, workers=2)
    return results["sink"]
'''
    interpreter = WhisperInterpreter(parse_program(source))
    assert interpreter.call("main", [dag_exec]) == 21


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_462_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
