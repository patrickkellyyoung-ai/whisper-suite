"""WHISP-448 acceptance: retry/backoff/DLQ lifecycle with a fake clock."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.dlq_lib import DlqError, RetryQueue  # noqa: E402


class Clock:
    def __init__(self, start=1000.0):
        self.now = start

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@pytest.fixture()
def queue():
    clock = Clock()
    return RetryQueue(base_delay=10.0, max_delay=25.0, clock=clock), clock


def test_success_path_acks(queue):
    q, _clock = queue
    q.submit("job-1")
    stats = q.process(lambda payload: None)
    assert (stats.processed, stats.succeeded, stats.retried, stats.dead) == (1, 1, 0, 0)
    assert len(q) == 0 and q.dead_count() == 0


def test_backoff_schedule_then_dead_letter(queue):
    q, clock = queue
    env_id = q.submit("flaky", max_attempts=3)
    calls = []

    def always_fail(payload):
        calls.append(payload)
        raise ValueError("nope")

    stats = q.process(always_fail)
    assert (stats.succeeded, stats.retried, stats.dead) == (0, 1, 0)
    env = q.get(env_id)
    assert env.attempts == 1 and env.not_before == clock.now + 10.0  # base * 2^0
    assert q.ready_count() == 0  # backing off, not ready

    clock.advance(10.0)
    assert q.ready_count() == 1
    q.process(always_fail)
    env = q.get(env_id)
    assert env.attempts == 2 and env.not_before == clock.now + 20.0  # base * 2^1

    clock.advance(20.0)
    stats = q.process(always_fail)
    assert (stats.retried, stats.dead) == (0, 1)
    assert len(q) == 0 and q.dead_count() == 1
    dead = q.dead_letters()[0]
    assert dead.id == env_id and dead.attempts == 3 and dead.exhausted
    assert len(dead.history) == 3
    assert all("ValueError: nope" in msg for _ts, msg in dead.history)
    assert calls == ["flaky"] * 3


def test_delay_cap_and_jitter():
    clock = Clock()
    q = RetryQueue(base_delay=10.0, max_delay=15.0, clock=clock,
                   jitter=lambda d: d + 1)
    env_id = q.submit("capped", max_attempts=5)
    q.nack(env_id, RuntimeError("x"))
    env = q.get(env_id)
    assert env.not_before == clock.now + 11.0  # min(15, 10) + jitter 1
    clock.advance(100)
    q.nack(env_id, RuntimeError("x"))
    assert env.not_before == clock.now + 16.0  # capped 15 + jitter 1


def test_replay_dead_letter(queue):
    q, clock = queue
    env_id = q.submit("poison", max_attempts=1)
    q.process(lambda p: (_ for _ in ()).throw(RuntimeError("bad")))
    assert q.dead_count() == 1
    assert q.replay(env_id) == 1
    assert q.dead_count() == 0 and len(q) == 1
    env = q.get(env_id)
    assert env.attempts == 0 and env.last_error is None
    assert len(env.history) == 1  # failure history preserved across replay
    stats = q.process(lambda p: None)
    assert stats.succeeded == 1 and len(q) == 0
    with pytest.raises(DlqError):
        q.replay("missing-id")


def test_ordering_and_delayed_submit(queue):
    q, clock = queue
    first = q.submit("first")
    q.submit("later", delay=100.0)
    third = q.submit("third")
    assert [e.id for e in q.ready()] == [first, third]
    clock.advance(100.0)
    assert [e.payload for e in q.ready()] == ["first", "third", "later"]


def test_limit_and_selective_success(queue):
    q, _clock = queue
    for i in range(5):
        q.submit(i)
    stats = q.process(lambda p: None, limit=2)
    assert stats.processed == 2 and stats.succeeded == 2 and len(q) == 3

    def picky(payload):
        if payload == 2:
            raise ValueError("two is cursed")

    stats2 = q.process(picky)
    assert (stats2.succeeded, stats2.retried) == (2, 1)


def test_validation(queue):
    q, _clock = queue
    with pytest.raises(DlqError):
        q.submit("x", max_attempts=0)
    with pytest.raises(DlqError):
        q.submit("x", delay=-1)
    with pytest.raises(DlqError):
        q.nack("unknown", RuntimeError("x"))
    with pytest.raises(DlqError):
        q.process("not-callable")  # type: ignore[arg-type]
    with pytest.raises(DlqError):
        RetryQueue(base_delay=-1)
    assert q.ack("unknown") is False


def test_purge_dead(queue):
    q, _clock = queue
    q.submit("a", max_attempts=1)
    q.submit("b", max_attempts=1)
    q.process(lambda p: (_ for _ in ()).throw(RuntimeError("x")))
    assert q.dead_count() == 2
    assert q.purge_dead() == 2 and q.dead_count() == 0
    assert q.purge_dead() == 0


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: backoff schedule exact, DLQ after max attempts, replay restores")
        print("WHISP-448 PASS: std.retry_queue dead-letter queue for resilient pipelines")
    raise SystemExit(rc)
