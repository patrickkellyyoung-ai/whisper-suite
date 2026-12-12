import threading
import time

import pytest

from atlas.cancellation import CancellationToken, CancelledError, new_session_id


def test_session_ids_are_unique():
    ids = {new_session_id() for _ in range(1000)}
    assert len(ids) == 1000


def test_cancel_sets_state_and_check_raises():
    tok = CancellationToken()
    assert not tok.is_cancelled
    tok.check()  # no raise while active
    assert tok.cancel("user") is True
    assert tok.is_cancelled
    assert tok.reason == "user"
    with pytest.raises(CancelledError) as exc:
        tok.check()
    assert exc.value.session_id == tok.session_id
    assert exc.value.reason == "user"


def test_cancel_is_idempotent_and_keeps_first_reason():
    tok = CancellationToken()
    assert tok.cancel("first") is True
    assert tok.cancel("second") is False
    assert tok.reason == "first"


def test_callbacks_fire_exactly_once():
    tok = CancellationToken()
    calls = []
    tok.on_cancel(lambda t: calls.append(t.session_id))
    tok.cancel("a")
    tok.cancel("b")
    assert calls == [tok.session_id]


def test_callback_registered_after_cancel_runs_immediately():
    tok = CancellationToken()
    tok.cancel("late")
    calls = []
    tok.on_cancel(lambda t: calls.append(t.reason))
    assert calls == ["late"]


def test_timeout_cancels_token():
    tok = CancellationToken(timeout=0.05)
    assert not tok.is_cancelled or tok.reason == "timeout"
    time.sleep(0.1)
    assert tok.is_cancelled
    assert tok.reason == "timeout"


def test_wait_returns_true_when_cancelled_from_other_thread():
    tok = CancellationToken()
    threading.Timer(0.05, tok.cancel, args=("bg",)).start()
    assert tok.wait(timeout=2.0) is True
    assert tok.reason == "bg"


def test_negative_timeout_rejected():
    with pytest.raises(ValueError) as exc:
        CancellationToken(timeout=-1)


    assert isinstance(exc.value, ValueError)
def test_concurrent_cancellation_isolates_siblings():
    """Acceptance: cancelling one token terminates it without affecting siblings."""
    tokens = [CancellationToken() for _ in range(32)]
    target = tokens[7]
    results = {}
    start = threading.Barrier(len(tokens) + 1)

    def worker(idx, tok):
        start.wait()
        steps = 0
        while steps < 10_000:
            try:
                tok.check()
            except CancelledError:
                results[idx] = ("cancelled", steps)
                return
            steps += 1
            if steps % 500 == 0:
                time.sleep(0.001)
        results[idx] = ("finished", steps)

    threads = [threading.Thread(target=worker, args=(i, t)) for i, t in enumerate(tokens)]
    for th in threads:
        th.start()
    start.wait()
    time.sleep(0.01)
    assert target.cancel("acceptance") is True
    for th in threads:
        th.join(timeout=10)
        assert not th.is_alive()

    assert results[7][0] == "cancelled"
    for i, tok in enumerate(tokens):
        if i == 7:
            continue
        assert not tok.is_cancelled
        assert tok.reason is None
        assert results[i][0] == "finished", f"sibling {i} was affected"


def test_concurrent_cancel_from_many_threads_fires_callback_once():
    tok = CancellationToken()
    fired = []
    tok.on_cancel(lambda t: fired.append(1))
    barrier = threading.Barrier(16)

    def hammer():
        barrier.wait()
        tok.cancel("race")

    ths = [threading.Thread(target=hammer) for _ in range(16)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    assert len(fired) == 1
    assert tok.reason == "race"
