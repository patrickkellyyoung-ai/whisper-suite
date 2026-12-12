import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.planning.dag import CycleError, TaskDag


def test_layers_are_parallelizable():
    dag = TaskDag()
    dag.add_dependency("a", "b")
    dag.add_dependency("a", "c")
    dag.add_dependency("b", "d")
    dag.add_dependency("c", "d")
    assert dag.layers() == [["a"], ["b", "c"], ["d"]]


def test_cycle_is_rejected_and_not_stored():
    dag = TaskDag()
    dag.add_dependency("a", "b")
    dag.add_dependency("b", "c")
    try:
        dag.add_dependency("c", "a")
        raise AssertionError("cycle accepted")
    except CycleError as exc:
        assert "a" in exc.nodes and "c" in exc.nodes
    assert dag.layers() == [["a"], ["b"], ["c"]]


def test_self_loop_is_a_cycle():
    dag = TaskDag()
    try:
        dag.add_dependency("only", "only")
        raise AssertionError("self loop accepted")
    except CycleError:
        pass
    assert dag.layers() == [["only"]]
