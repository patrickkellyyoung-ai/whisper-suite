"""Real failing/recovering calls, HTTP retries, and concurrent recovery probes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import time
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from whisper_lang.stdlib.mock_http import MockHTTP, Response
from whisper_lang.stdlib.retry_lib import CircuitBreaker, CircuitOpen, retry


def test_real_http_retries_then_recovers():
    calls = []
    def response(_):
        calls.append(1)
        return Response(b"ready" if len(calls) == 3 else b"unavailable",
                        200 if len(calls) == 3 else 503)
    with MockHTTP().route("GET", "/", response) as server:
        @retry(attempts=3, delay=0.001, exceptions=(HTTPError,))
        def fetch():
            try:
                with urlopen(server.url, timeout=2) as result:
                    return result.read()
            except HTTPError as exc:
                exc.close()
                raise
        assert fetch() == b"ready"
        assert len(server.requests) == 3


def test_exhaustion_preserves_original_error_and_nonselected_errors():
    error = OSError("real backend failure")
    calls = []
    @retry(attempts=3, delay=0)
    def fail():
        calls.append(1)
        raise error
    with pytest.raises(OSError) as exc:
        fail()
    assert exc.value is error and len(calls) == 3
    @retry(attempts=5, delay=0)
    def invalid():
        raise ValueError("not transient")
    with pytest.raises(ValueError):
        invalid()


def test_circuit_blocks_then_one_probe_recovers():
    breaker = CircuitBreaker(failures=1, reset_after=0.01)
    def fail():
        raise OSError("down")
    with pytest.raises(OSError):
        breaker.call(fail)
    called = []
    with pytest.raises(CircuitOpen):
        breaker.call(lambda: called.append(1))
    assert called == []
    time.sleep(0.02)
    entered, release = threading.Event(), threading.Event()
    def probe():
        entered.set()
        if not release.wait(2):
            raise TimeoutError("test probe not released")
        return 42
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(breaker.call, probe)
        try:
            assert entered.wait(1)
            with pytest.raises(CircuitOpen):
                breaker.call(lambda: 0)
        finally:
            release.set()
        assert future.result(timeout=2) == 42
    assert breaker.state == "closed"
    assert breaker.call(lambda x: x + 1, 4) == 5


def test_late_success_does_not_reset_newly_opened_circuit():
    breaker = CircuitBreaker(failures=1, reset_after=1)
    entered, release = threading.Event(), threading.Event()
    def slow_success():
        entered.set()
        release.wait(2)
        return 1
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(breaker.call, slow_success)
        try:
            assert entered.wait(1)
            with pytest.raises(OSError):
                breaker.call(lambda: (_ for _ in ()).throw(OSError("trip")))
        finally:
            release.set()
        assert future.result(timeout=2) == 1
    assert breaker.state == "open"


def test_unselected_probe_failure_releases_probe_and_validation():
    breaker = CircuitBreaker(failures=1, reset_after=0)
    with pytest.raises(OSError):
        breaker.call(lambda: (_ for _ in ()).throw(OSError()))
    with pytest.raises(ValueError):
        breaker.call(lambda: (_ for _ in ()).throw(ValueError("bad input")))
    assert breaker.state == "open"
    assert breaker.call(lambda: "recovered") == "recovered"
    for kwargs in ({"attempts": 0}, {"delay": float("nan")}, {"backoff": 0}, {"exceptions": (KeyboardInterrupt,)}):
        with pytest.raises(ValueError):
            retry(**kwargs)


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-577 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
