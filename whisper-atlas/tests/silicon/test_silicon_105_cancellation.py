"""Request-scoped cancellation and generation abort behavior."""
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.cancellation import CancelledError
from atlas.silicon.cancellation import RequestCancellationRegistry, abort_generation


class StepGenerator:
    def __init__(self):
        self.steps = 0

    def generate(self, prompt_tokens, config, cancel_token):
        for value in range(config):
            cancel_token.check()
            self.steps += 1
            yield value


def test_requests_are_isolated_and_finish_removes_state():
    registry = RequestCancellationRegistry()
    first = registry.begin("req-a")
    second = registry.begin("req-b")
    registry.cancel("req-a", "disconnect")
    assert first.is_cancelled and not second.is_cancelled
    assert registry.state("req-a").reason == "disconnect"
    assert registry.active_ids() == ("req-a", "req-b")
    assert registry.finish("req-a") and not registry.finish("req-a")
    assert registry.active_ids() == ("req-b",)


def test_abort_mid_generation_stops_at_next_safe_point():
    registry = RequestCancellationRegistry()
    token = registry.begin("stream")
    generator = StepGenerator()
    stream = iter(generator.generate([], 10, token))
    assert next(stream) == 0
    assert next(stream) == 1
    state = abort_generation(registry, "stream", reason="client_abort")
    assert state.cancelled and state.reason == "client_abort"
    try:
        next(stream)
    except CancelledError as exc:
        assert exc.session_id == "stream" and exc.reason == "client_abort"
    else:
        raise AssertionError("stream must stop after cancellation at a decode boundary")
    assert generator.steps == 2


def test_callback_runs_once_and_unknown_request_fails():
    registry = RequestCancellationRegistry()
    token = registry.begin("callback")
    events = []
    token.on_cancel(lambda current: events.append(current.reason))
    assert registry.cancel("callback", "shutdown")
    assert not registry.cancel("callback", "duplicate")
    assert events == ["shutdown"]
    try:
        registry.cancel("missing")
    except KeyError:
        pass
    else:
        raise AssertionError("unknown cancellation IDs must not be ignored")


def test_duplicate_ids_and_empty_reasons_rejected():
    registry = RequestCancellationRegistry()
    registry.begin("unique")
    for operation in (lambda: registry.begin("unique"),
                      lambda: registry.begin(" "),
                      lambda: registry.cancel("unique", " ")):
        try:
            operation()
        except ValueError:
            pass
        else:
            raise AssertionError("invalid request lifecycle value must fail")


def main():
    test_requests_are_isolated_and_finish_removes_state()
    test_abort_mid_generation_stops_at_next_safe_point()
    test_callback_runs_once_and_unknown_request_fails()
    test_duplicate_ids_and_empty_reasons_rejected()
    print("SILICON-105 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
