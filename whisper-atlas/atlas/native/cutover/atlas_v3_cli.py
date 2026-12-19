"""Native Whisper ATLAS v3 command line: serve, benchmark, diagnose, inspect.

The CLI talks directly to the in-process Pure Silicon engine and unified ATLAS
HTTP server. It does not start llama.cpp or any inference-server subprocess.
With no arguments it runs a small executable acceptance check, which lets the
runner CLI capture a meaningful pass token; use an explicit command to work.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PASS_TOKEN = "ATLAS3_180_OK"
BACKENDS = ("auto", "cpu", "cuda", "wgpu")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="atlas-v3", description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--serve", action="store_true", help="start the unified native ATLAS HTTP API and dashboard")
    modes.add_argument("--bench", action="store_true", help="benchmark real Pure Silicon vector addition")
    modes.add_argument("--doctor", action="store_true", help="probe and verify native compute backends")
    modes.add_argument("--inspect", metavar="MODEL", help="inspect model metadata without loading weights")
    modes.add_argument("--self-test", action="store_true", help="run numerical, edge-case, and live HTTP checks")
    parser.add_argument("--host", default="127.0.0.1", help="server bind host (default: loopback only)")
    parser.add_argument("--port", type=int, default=11435, help="server port (1..65535)")
    parser.add_argument("--db", type=Path, default=None, help="SQLite registry path for --serve")
    parser.add_argument("--backend", choices=BACKENDS, default="auto", help="native backend preference")
    parser.add_argument("--profile", choices=("default", "swarm"), default="default")
    parser.add_argument("--preload", default=None, help="model alias or local model path to load at server startup")
    parser.add_argument("--size", type=int, default=65536, help="benchmark vector length (1..16,777,216)")
    parser.add_argument("--repeats", type=int, default=7, help="benchmark repetitions (1..100)")
    parser.add_argument("--json", action="store_true", help="emit machine-readable output")
    return parser


def _json(payload: dict) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


def inspect_model(path: str | Path) -> dict:
    """Read model metadata through ATLAS's existing header-only inspector."""
    from atlas.inspector import inspect_model as atlas_inspect

    target = Path(path).expanduser()
    if target.is_dir():
        preferred = target / "model.safetensors"
        candidates = [preferred] if preferred.is_file() else sorted(target.glob("*.gguf")) + sorted(target.glob("*.safetensors"))
        if not candidates:
            raise ValueError(f"no GGUF or safetensors model found in {target}")
        target = candidates[0]
    info = atlas_inspect(target)
    info["path"] = str(target.resolve())
    return info


def doctor(backend: str = "auto") -> dict:
    """Probe every silicon backend and execute a real vector-add verification."""
    from atlas.native.cutover.silicon_selector import SiliconDeviceSelector

    selector = SiliconDeviceSelector(verify=True, n_probe=2048)
    scores = selector.probe_all()
    selectable = selector.selectable(scores)
    if not selectable:
        raise RuntimeError("no verified native silicon backend is available")
    chosen = max(selectable, key=lambda score: score.score) if backend == "auto" else next(
        (score for score in scores if score.backend == backend and score.available and score.verified), None)
    if chosen is None:
        raise RuntimeError(f"requested backend {backend!r} is unavailable or failed numerical verification")
    return {"ok": True, "selected": chosen.backend, "scores": [score.to_dict() for score in scores],
            "evidence": f"verified vector addition on {chosen.backend}"}


def run_benchmark(*, backend: str = "auto", size: int = 65536, repeats: int = 7) -> dict:
    """Run and validate repeated native vector addition; report measured rates."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if not isinstance(size, int) or isinstance(size, bool) or not 1 <= size <= 16_777_216:
        raise ValueError("size must be an integer from 1 to 16,777,216")
    if not isinstance(repeats, int) or isinstance(repeats, bool) or not 1 <= repeats <= 100:
        raise ValueError("repeats must be an integer from 1 to 100")

    import numpy as np
    from atlas.native.cutover.silicon_selector import select_device

    selection = select_device(preferred=None if backend == "auto" else backend, verify=True)
    engine = selection.engine
    rng = np.random.default_rng(8103)
    left = rng.standard_normal(size).astype(np.float32)
    right = rng.standard_normal(size).astype(np.float32)
    expected = left + right

    def execute() -> np.ndarray:
        result = engine.elementwise_add(left, right)
        if hasattr(result, "detach"):
            result = result.detach().cpu().numpy()
        return np.asarray(result, dtype=np.float32)

    warmup = execute()
    if warmup.shape != expected.shape or not np.allclose(warmup, expected, rtol=1e-5, atol=1e-6):
        raise RuntimeError("selected backend returned numerically incorrect vector-add output")
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        actual = execute()
        timings.append(time.perf_counter() - start)
        if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=1e-5, atol=1e-6):
            raise RuntimeError("backend numerical validation failed during benchmark")
    median = statistics.median(timings)
    return {"ok": True, "backend": selection.backend, "size": size, "repeats": repeats,
            "median_ms": round(median * 1000, 4), "min_ms": round(min(timings) * 1000, 4),
            "effective_gb_s": round((size * 3 * 4 / median) / 1e9, 4),
            "max_abs_error": float(np.max(np.abs(warmup - expected))), "verified": True}


def _serve(args: argparse.Namespace) -> int:
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be from 1 to 65535")
    from atlas.api.app import run_server

    run_server(host=args.host, port=args.port, db_path=args.db, profile=args.profile,
               preload=args.preload, backend=args.backend)
    return 0


def _self_test() -> dict:
    """Check numeric correctness, validation edges, inspection, and a live API."""
    import numpy as np
    from atlas.api.app import AtlasRuntimeManager, UnifiedAtlasServer
    from atlas.native.cutover.silicon_selector import select_device

    # Numerical test uses the real selected CPU engine and includes a 1-element edge case.
    selection = select_device(preferred="cpu", verify=True)
    one = selection.engine.elementwise_add([1.25], [-0.5])
    if hasattr(one, "detach"):
        one = one.detach().cpu().numpy()
    if not np.allclose(np.asarray(one), [0.75], rtol=0, atol=1e-7):
        raise AssertionError("single-element CPU addition produced the wrong value")
    bench = run_benchmark(backend="cpu", size=257, repeats=2)
    if not bench["verified"] or bench["size"] != 257 or bench["max_abs_error"] > 1e-6:
        raise AssertionError(f"benchmark correctness gate failed: {bench}")
    for kwargs in ({"size": 0}, {"size": 16_777_217}, {"repeats": 0}, {"backend": "llama-server"}):
        try:
            run_benchmark(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"invalid benchmark options were accepted: {kwargs}")

    fixture = ROOT / "fixtures" / "golden_llama_tiny" / "model_f32.gguf"
    metadata = inspect_model(fixture)
    if metadata.get("format") != "GGUF" or metadata.get("arch") != "llama" or metadata.get("tensor_count") != 21:
        raise AssertionError(f"header-only model inspection returned unexpected metadata: {metadata}")

    # Live integration: start the unified HTTP service on an ephemeral loopback port,
    # then query its actual health endpoint and ensure teardown closes the listener.
    db_path = ROOT / "state" / f"atlas3-cli-test-{uuid.uuid4().hex}.sqlite3"
    server = None
    thread = None
    try:
        runtime = AtlasRuntimeManager(db_path=db_path)
        server = UnifiedAtlasServer(("127.0.0.1", 0), runtime, ROOT / "dashboard")
        thread = threading.Thread(target=server.serve_forever, name="atlas-v3-cli-smoke", daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/health"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=5) as response:
            health = json.load(response)
        if health.get("service") != "whisper-atlas" or health.get("status") != "ok":
            raise AssertionError(f"live unified server health response was invalid: {health}")
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=5)
            if thread.is_alive():
                raise AssertionError("live ATLAS server failed to stop")
        for suffix in ("", "-wal", "-shm"):
            Path(str(db_path) + suffix).unlink(missing_ok=True)
    return {"numeric_backend": "cpu", "benchmark": bench, "inspection": {
                "format": metadata["format"], "arch": metadata["arch"], "tensors": metadata["tensor_count"]},
            "live_health": health}


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.serve:
            return _serve(args)
        if args.bench:
            result = run_benchmark(backend=args.backend, size=args.size, repeats=args.repeats)
            if args.json:
                _json(result)
            else:
                print(f"{result['backend']} {result['size']} elements: {result['median_ms']} ms median, "
                      f"{result['effective_gb_s']} GB/s, max error {result['max_abs_error']:.3g}")
            return 0
        if args.doctor:
            result = doctor(args.backend)
            _json(result) if args.json else [print(f"{s['backend']}: available={s['available']} verified={s['verified']} score={s['score']}") for s in result["scores"]]
            return 0
        if args.inspect:
            result = inspect_model(args.inspect)
            _json(result)
            return 0
        result = _self_test()
        print(f"{PASS_TOKEN} cpu={result['numeric_backend']} inspect={result['inspection']['tensors']} tensors "
              f"health={result['live_health']['status']}")
        return 0
    except (OSError, RuntimeError, ValueError, ImportError, LookupError) as exc:
        print(f"atlas-v3: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
