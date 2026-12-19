"""Real workflow transitions, malformed declarations, history and concurrency."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from whisper_lang.stdlib import fsm_lib
from whisper_lang.stdlib.fsm_lib import FSMError, StateMachine


def test_declarative_workflow_self_loop_retry_and_terminal_state():
    machine = StateMachine("queued", {
        "queued": {"run": "running"},
        "running": {"retry": "queued", "tick": "running", "finish": "done"},
        "done": {},
    }, finals=["done"])
    assert machine.allowed_events() == ["run"] and not machine.can("finish")
    first = machine.dispatch("run")
    assert (first.previous, first.current, first.index) == ("queued", "running", 1)
    machine.dispatch("tick")
    machine.dispatch("retry")
    machine.send("run")
    machine.send("finish")
    assert machine.state == "done" and machine.steps == 5 and machine.is_final
    assert machine.allowed_events() == [] and not machine.can("run")
    snapshot = machine.snapshot()
    with pytest.raises(FSMError) as caught:
        machine.dispatch("run")
    assert caught.value.code == "FINAL_STATE"
    assert caught.value.state == "done" and caught.value.event == "run"
    assert machine.snapshot() == snapshot


def test_invalid_event_leaves_all_machine_state_unchanged():
    machine = StateMachine("a", {"a": {"next": "b"}, "b": {}})
    before = machine.snapshot()
    with pytest.raises(FSMError) as caught:
        machine.dispatch("missing")
    assert caught.value.code == "INVALID_TRANSITION" and caught.value.state == "a"
    assert machine.snapshot() == before
    with pytest.raises(FSMError):
        machine.dispatch("")
    assert machine.dispatch("next").current == "b"


def test_config_roundtrip_and_mutations_cannot_change_declared_transitions():
    transitions = {"a": {"go": "b"}, "b": {"back": "a"}}
    machine = StateMachine("a", transitions, max_history=3)
    transitions["a"]["go"] = "a"
    config = machine.configuration()
    restored = StateMachine.from_config(json.loads(json.dumps(config)))
    config["transitions"]["a"]["go"] = "a"
    assert machine.dispatch("go").current == restored.dispatch("go").current == "b"
    for _ in range(5):
        machine.dispatch("back")
        machine.dispatch("go")
    assert machine.steps == 11
    assert [item.index for item in machine.history()] == [9, 10, 11]
    copied = machine.history()
    copied.clear()
    snapshot = machine.snapshot()
    snapshot["history"][0]["current"] = "forged"
    assert machine.history()[0].current == "b"
    assert len(machine.history()) == 3


def test_malformed_targets_finals_names_and_config_are_rejected():
    declarations = [
        ("missing", {"a": {}}, {}),
        ("a", {"a": {"go": "typo"}}, {}),
        ("a", {"a": []}, {}),
        ("a", {"a": {"": "a"}}, {}),
        ("a", {"a": {"go": "a"}}, {"finals": ["a"]}),
        ("a", {"a": {}}, {"finals": ["unknown"]}),
        ("a", {"a": {}}, {"finals": "a"}),
        ("a", {"a": {}}, {"max_history": True}),
    ]
    for initial, transitions, options in declarations:
        with pytest.raises(FSMError):
            StateMachine(initial, transitions, **options)
    with pytest.raises(FSMError):
        StateMachine.from_config({"initial": "a", "transitions": {"a": {}}, "typo": 2})


def test_actual_concurrent_dispatch_preserves_unique_step_order_and_state():
    machine = StateMachine("a", {"a": {"tick": "b"}, "b": {"tick": "a"}}, max_history=20)
    barrier = threading.Barrier(4)

    def worker():
        barrier.wait(timeout=5)
        return [machine.dispatch("tick").index for _ in range(1000)]

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(worker) for _ in range(4)]
        indices = [index for future in futures for index in future.result(timeout=10)]
    assert sorted(indices) == list(range(1, 4001))
    assert machine.state == "a" and machine.steps == 4000
    assert [item.index for item in machine.history()] == list(range(3981, 4001))
    assert all(item.current != item.previous for item in machine.history())


def test_real_whisper_vm_dispatches_public_fsm_module():
    from whisper_lang.frontend.parser import parse_program
    from whisper_lang.vm.interpreter import WhisperInterpreter

    source = '''
fn main(fsm):
    let machine = fsm.create("idle", {"idle": {"start": "busy"}, "busy": {}})
    machine.dispatch("start")
    return machine.state
'''
    interpreter = WhisperInterpreter(parse_program(source))
    assert interpreter.call("main", [fsm_lib]) == "busy"


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_461_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
