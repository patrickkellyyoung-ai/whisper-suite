import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.stdlib.queue_lib import JobQueue, LeaseError, QueueError


def test_actual_disk_reopen_preserves_payload_priority_fifo_and_ack(tmp_path):
    path = tmp_path / "jobs.db"
    with JobQueue(path) as queue:
        first = queue.enqueue({"message": "caf\u00e9", "items": [None, True, 7]})
        second = queue.enqueue(["high", 2], priority=10)
        third = queue.enqueue(["high", 3], priority=10)
    with JobQueue(path) as queue:
        job = queue.reserve()
        assert job.id == second and job.payload == ["high", 2] and job.attempts == 1
        queue.ack(job)
    with JobQueue(path) as queue:
        assert queue.get(second).status == "done"
        job = queue.reserve()
        assert job.id == third
        queue.ack(job)
        job = queue.reserve()
        assert job.id == first and job.payload == {"message": "caf\u00e9", "items": [None, True, 7]}
        queue.ack(job)
        assert queue.reserve() is None
        assert queue.counts() == {"ready": 0, "reserved": 0, "done": 3, "failed": 0}
    print("real SQLite reopen: priority/FIFO, exact JSON payload and acknowledgements persisted")


def test_nack_retry_limit_delayed_visibility_and_explicit_requeue(tmp_path):
    with JobQueue(tmp_path / "jobs.db") as queue:
        job_id = queue.enqueue("work", max_attempts=2)
        first = queue.reserve()
        queue.nack(first, "transient disk failure", delay=0.05)
        assert queue.reserve() is None
        assert queue.get(job_id).last_error == "transient disk failure"
        time.sleep(0.08)
        second = queue.reserve()
        assert second.id == job_id and second.attempts == 2
        with pytest.raises(LeaseError):
            queue.ack(first)
        queue.nack(second, "permanent failure")
        assert queue.get(job_id).status == "failed"
        assert queue.reserve() is None
        queue.retry(job_id)
        retried = queue.reserve()
        assert retried.attempts == 1
        queue.ack(retried)
        with pytest.raises(QueueError, match="not failed"):
            queue.retry(job_id)


def test_expired_delivery_recovery_and_stale_ack_across_reopen(tmp_path):
    path = tmp_path / "jobs.db"
    with JobQueue(path) as queue:
        job_id = queue.enqueue("recover", max_attempts=2)
        expired = queue.reserve(lease_seconds=0.03)
    time.sleep(0.06)
    with JobQueue(path) as queue:
        replacement = queue.reserve(lease_seconds=1)
        assert replacement.id == job_id and replacement.attempts == 2
        assert replacement.lease_token != expired.lease_token
        for operation in (lambda: queue.ack(expired), lambda: queue.nack(expired, "bad"),
                          lambda: queue.renew(expired)):
            with pytest.raises(LeaseError):
                operation()
        renewed = queue.renew(replacement, lease_seconds=5)
        assert renewed.lease_until > replacement.lease_until
        queue.ack(renewed)
        with pytest.raises(LeaseError):
            queue.ack(renewed)


def test_final_expired_attempt_is_failed_not_redelivered(tmp_path):
    with JobQueue(tmp_path / "jobs.db") as queue:
        job_id = queue.enqueue("one chance", max_attempts=1)
        expired = queue.reserve(lease_seconds=0.02)
        time.sleep(0.05)
        with pytest.raises(LeaseError):
            queue.ack(expired)
        assert queue.reserve() is None
        final = queue.get(job_id)
        assert final.status == "failed" and final.last_error == "delivery lease expired"


def test_independent_worker_connections_never_double_reserve(tmp_path):
    path = tmp_path / "jobs.db"
    with JobQueue(path) as queue:
        ids = {queue.enqueue({"index": index}) for index in range(40)}

    def worker(_):
        completed = []
        with JobQueue(path) as queue:
            while (job := queue.reserve()) is not None:
                assert job.attempts == 1
                completed.append(job.id)
                queue.ack(job)
        return completed

    with ThreadPoolExecutor(max_workers=4) as pool:
        received = [job for completed in pool.map(worker, range(4)) for job in completed]
    assert len(received) == 40 and set(received) == ids
    with JobQueue(path) as queue:
        assert queue.counts()["done"] == 40
    print("four independent SQLite worker connections processed 40 unique actual jobs")


def test_real_whisper_pyimport_can_enqueue_and_ack(tmp_path):
    from whisper_lang.runtime.pyimport import execute_wh_with_pyimport

    # repr supplies a quoted Python-compatible literal to the existing function interpreter.
    path = repr(str(tmp_path / "interop.db"))
    source = f"""
pyimport whisper_lang.stdlib.queue_lib as jobs
fn main():
    let queue = jobs.JobQueue({path})
    let identifier = queue.enqueue({{"value": 21}})
    let delivery = queue.reserve()
    queue.ack(delivery)
    queue.close()
    return delivery.payload["value"] * 2
"""
    assert execute_wh_with_pyimport(source) == 42
    with JobQueue(tmp_path / "interop.db") as queue:
        assert queue.counts()["done"] == 1


def test_invalid_input_and_closed_queue_do_not_succeed(tmp_path):
    queue = JobQueue(tmp_path / "jobs.db")
    for options in ({"priority": True}, {"max_attempts": 0}, {"delay": -1}, {"delay": float("inf")}):
        with pytest.raises(ValueError):
            queue.enqueue("bad", **options)
    with pytest.raises(ValueError):
        queue.enqueue(float("nan"))
    with pytest.raises(TypeError):
        queue.enqueue(object())
    with pytest.raises(ValueError):
        queue.reserve(lease_seconds=0)
    assert queue.counts()["ready"] == 0
    queue.close()
    queue.close()
    with pytest.raises(QueueError, match="closed"):
        queue.enqueue("after close")
