"""Concurrent 8-agent HTTP stress harness for the native Whisper ATLAS service.

Starts the real unified ATLAS server on an ephemeral loopback port, synchronizes
independent clients, and measures validated health/readiness/model/dashboard
requests. It intentionally does not preload a model or spawn an inference
server: this isolates API admission, SQLite registry reads, and HTTP concurrency.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PASS_TOKEN = "ATLAS3_145_R2_OK"
ROUTES = ("/health", "/ready", "/v1/atlas/models", "/")


class StressTestError(RuntimeError):
    pass


def _check_response(route: str, status: int, content_type: str, body: bytes) -> dict:
    if status != 200:
        raise StressTestError(f"{route} returned HTTP {status}")
    if route == "/":
        if not content_type.startswith("text/html") or b"Whisper ATLAS" not in body:
            raise StressTestError("dashboard response is not the shipped ATLAS HTML")
        return {"ok": True, "bytes": len(body)}
    if not content_type.startswith("application/json"):
        raise StressTestError(f"{route} returned unexpected content type {content_type!r}")
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StressTestError(f"{route} returned invalid JSON: {exc}") from exc
    if route == "/health" and (payload.get("service") != "whisper-atlas" or payload.get("status") != "ok"):
        raise StressTestError(f"health contract failed: {payload}")
    if route == "/ready" and (payload.get("ready") is not True or not isinstance(payload.get("models"), int)):
        raise StressTestError(f"readiness contract failed: {payload}")
    if route == "/v1/atlas/models":
        models = payload.get("models")
        if not isinstance(models, list):
            raise StressTestError("model-list response must carry a models array")
        ids = [str(model.get("model_id")) for model in models]
        if len(ids) != len(set(ids)):
            raise StressTestError("model-list response contains duplicate model IDs")
    return payload


def _validate_config(workers: int, requests_per_agent: int, timeout: float) -> None:
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 64:
        raise ValueError("workers must be an integer from 1 to 64")
    if isinstance(requests_per_agent, bool) or not isinstance(requests_per_agent, int) or not 1 <= requests_per_agent <= 1000:
        raise ValueError("requests_per_agent must be an integer from 1 to 1000")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0.05 <= timeout <= 120:
        raise ValueError("timeout must be from 0.05 to 120 seconds")


def run_stress(*, workers: int = 8, requests_per_agent: int = 4, timeout: float = 5.0) -> dict:
    """Run synchronized real HTTP traffic and return validated latency metrics."""
    _validate_config(workers, requests_per_agent, timeout)
    from atlas.api.app import AtlasRuntimeManager, UnifiedAtlasServer

    db_path = ROOT / "state" / f"atlas3-swarm-stress-{uuid.uuid4().hex}.sqlite3"
    server = None
    server_thread = None
    try:
        runtime = AtlasRuntimeManager(db_path=db_path)
        server = UnifiedAtlasServer(("127.0.0.1", 0), runtime, ROOT / "dashboard")
        server_thread = threading.Thread(target=server.serve_forever, name="atlas-swarm-stress-server", daemon=True)
        server_thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}"
        barrier = threading.Barrier(workers)
        errors: list[str] = []
        results: list[dict] = []
        result_lock = threading.Lock()

        def agent(agent_index: int) -> list[dict]:
            agent_name = f"swarm-agent-{agent_index + 1:02d}"
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            local: list[dict] = []
            try:
                barrier.wait(timeout=timeout)
            except threading.BrokenBarrierError as exc:
                raise StressTestError("all clients did not reach the synchronized start") from exc
            for index in range(requests_per_agent):
                route = ROUTES[(agent_index + index) % len(ROUTES)]
                request = urllib.request.Request(base_url + route, headers={"Connection": "close", "X-Atlas-Agent": agent_name})
                started = time.perf_counter()
                try:
                    with opener.open(request, timeout=timeout) as response:
                        body = response.read()
                        payload = _check_response(route, response.status,
                                                  response.headers.get_content_type(), body)
                    elapsed = time.perf_counter() - started
                    local.append({"agent": agent_name, "route": route, "latency_ms": elapsed * 1000,
                                  "bytes": len(body), "valid": True,
                                  "model_count": len(payload["models"]) if route == "/v1/atlas/models" else None})
                except (OSError, urllib.error.URLError, StressTestError) as exc:
                    local.append({"agent": agent_name, "route": route, "valid": False, "error": str(exc)})
            with result_lock:
                results.extend(local)
                errors.extend(f"{item['agent']} {item['route']}: {item['error']}" for item in local if not item["valid"])
            return local

        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="atlas-agent") as pool:
            futures = [pool.submit(agent, index) for index in range(workers)]
            for future in as_completed(futures, timeout=timeout * (requests_per_agent + 2)):
                future.result()
        elapsed = time.perf_counter() - started
        expected = workers * requests_per_agent
        if len(results) != expected:
            raise StressTestError(f"completed {len(results)} requests, expected {expected}")
        if errors:
            raise StressTestError("HTTP stress run had failed requests: " + "; ".join(errors[:8]))
        latencies = sorted(item["latency_ms"] for item in results)
        route_counts = {route: sum(item["route"] == route for item in results) for route in ROUTES}
        p95_index = max(0, min(len(latencies) - 1, int((len(latencies) - 1) * 0.95)))
        return {"ok": True, "workers": workers, "requests_per_agent": requests_per_agent,
                "total_requests": len(results), "elapsed_s": round(elapsed, 4),
                "requests_per_second": round(len(results) / elapsed, 2),
                "latency_ms": {"min": round(latencies[0], 3), "mean": round(statistics.mean(latencies), 3),
                               "median": round(statistics.median(latencies), 3), "p95": round(latencies[p95_index], 3),
                               "max": round(latencies[-1], 3)},
                "route_counts": route_counts,
                "agent_counts": {f"swarm-agent-{i + 1:02d}": sum(item["agent"] == f"swarm-agent-{i + 1:02d}" for item in results)
                                 for i in range(workers)},
                "validated_responses": sum(item["valid"] for item in results)}
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if server_thread is not None:
            server_thread.join(timeout=5)
            if server_thread.is_alive():
                raise StressTestError("stress-test server did not shut down")
        for suffix in ("", "-wal", "-shm"):
            Path(str(db_path) + suffix).unlink(missing_ok=True)


def _self_test() -> None:
    for workers, calls, timeout in ((0, 1, 1), (65, 1, 1), (2, 0, 1), (2, 2, 0.01)):
        try:
            _validate_config(workers, calls, timeout)
        except ValueError:
            continue
        raise AssertionError(f"invalid stress configuration passed validation: {(workers, calls, timeout)}")
    report = run_stress(workers=8, requests_per_agent=4, timeout=5)
    if report["total_requests"] != 32 or report["validated_responses"] != 32:
        raise AssertionError(f"not all 8-agent responses were validated: {report}")
    if report["route_counts"] != {"/health": 8, "/ready": 8, "/v1/atlas/models": 8, "/": 8}:
        raise AssertionError(f"route coverage was incomplete: {report['route_counts']}")
    if any(count != 4 for count in report["agent_counts"].values()):
        raise AssertionError(f"agent request accounting is incorrect: {report['agent_counts']}")
    if report["latency_ms"]["min"] < 0 or report["latency_ms"]["max"] < report["latency_ms"]["min"]:
        raise AssertionError(f"latency measurements are invalid: {report['latency_ms']}")
    print(f"{PASS_TOKEN} agents={report['workers']} requests={report['total_requests']} "
          f"rps={report['requests_per_second']} p95_ms={report['latency_ms']['p95']} routes={len(report['route_counts'])}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", action="store_true", help="run the HTTP swarm stress test")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--requests-per-agent", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.stress:
            report = run_stress(workers=args.workers, requests_per_agent=args.requests_per_agent, timeout=args.timeout)
            if args.json:
                print(json.dumps(report, indent=2, sort_keys=True))
            else:
                print(f"{PASS_TOKEN} agents={report['workers']} requests={report['total_requests']} "
                      f"rps={report['requests_per_second']} p95_ms={report['latency_ms']['p95']}")
            return 0
        _self_test()
        return 0
    except (OSError, RuntimeError, ValueError, urllib.error.URLError) as exc:
        print(f"ATLAS swarm stress: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
