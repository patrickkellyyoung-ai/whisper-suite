"""ATLAS-285: reproducible benchmark harness for Whisper ATLAS.

Records one benchmark run with the fields the release report needs:

  load_ms, ttft_ms, prefill_tps, decode_tps, peak_ram_mb, peak_vram_mb,
  hardware, git_sha

plus enough provenance (backend, workload, token counts, timestamp) that a
third party can reproduce the number. Output is structured JSON and a
Markdown table.

Honesty rules:
  * Every timing is measured with ``time.perf_counter`` around real work.
    Nothing is estimated, back-filled from a formula, or hardcoded.
  * Memory is sampled from the live process (``psutil`` RSS) and from
    ``nvidia-smi`` when present. With no CUDA device ``peak_vram_mb`` and the
    ``gpus`` list are ``null`` / empty, never a made-up number.
  * With no git repository above this file, ``git_sha`` is ``null`` and
    ``git_dirty`` is ``null`` — the run is still recorded.
  * A backend that cannot execute is a run error, not a zero-throughput row.

The harness is backend-agnostic: anything exposing ``prefill(ids)`` and
``decode_step(token_id)`` (the ``atlas.engine.generator.ModelBackend``
protocol) can be measured. The built-in ``NumpyMatmulBackend`` is a real,
deterministic CPU workload used to validate the harness on machines with no
model weights; it is labelled ``synthetic:numpy-matmul`` so it is never
mistaken for a model result.

Usage:
    python benchmarks/harness.py [--repeat 5] [--prompt-tokens 128]
                                 [--max-new-tokens 16] [--hidden 256]
                                 [--vocab 1024] [--json out.json]
                                 [--markdown out.md]

Prints the Markdown table, writes the JSON record when asked, and prints
``ATLAS-285 PASS`` with exit code 0 only when every requested repetition ran.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "atlas-benchmark-v1"
PASS_TOKEN = "ATLAS-285 PASS"

REQUIRED_FIELDS = (
    "load_ms",
    "ttft_ms",
    "prefill_tps",
    "decode_tps",
    "peak_ram_mb",
    "peak_vram_mb",
    "hardware",
    "git_sha",
)


class Backend(Protocol):
    """Minimal prefill + cached single-token decode interface."""

    def prefill(self, prompt_tokens: Sequence[int]) -> Sequence[float]:
        ...

    def decode_step(self, token_id: int) -> Sequence[float]:
        ...


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------

def _find_git_dir(start: Path) -> Path | None:
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def git_provenance(start: Path | str = ROOT) -> dict[str, Any]:
    """Return commit SHA + dirty flag, or nulls when there is no repository."""
    start = Path(start)
    repo = _find_git_dir(start)
    result: dict[str, Any] = {"git_sha": None, "git_dirty": None, "repo_root": None}
    if repo is None:
        return result
    result["repo_root"] = str(repo)
    try:
        sha = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if sha.returncode == 0:
            result["git_sha"] = sha.stdout.strip() or None
        status = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True, text=True, timeout=20, check=False,
        )
        if status.returncode == 0:
            result["git_dirty"] = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return result
    return result


def _nvidia_gpus() -> list[dict[str, Any]]:
    """Live GPU list via nvidia-smi; empty list when CUDA is unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if out.returncode != 0:
        return []
    gpus = []
    for line in out.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            gpus.append({
                "name": parts[0],
                "total_mb": float(parts[1]),
                "used_mb": float(parts[2]),
            })
        except ValueError:
            continue
    return gpus


def collect_hardware() -> dict[str, Any]:
    """Real machine description: OS, CPU, RAM, Python, GPUs."""
    info: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "python": platform.python_version(),
        "cpu_logical": None,
        "cpu_physical": None,
        "total_ram_mb": None,
        "available_ram_mb": None,
        "gpus": _nvidia_gpus(),
    }
    try:
        import psutil

        info["cpu_logical"] = psutil.cpu_count(logical=True)
        info["cpu_physical"] = psutil.cpu_count(logical=False)
        vm = psutil.virtual_memory()
        info["total_ram_mb"] = round(vm.total / (1024 * 1024), 1)
        info["available_ram_mb"] = round(vm.available / (1024 * 1024), 1)
    except ImportError:
        if hasattr(platform, "uname"):
            info["processor"] = platform.uname().processor or info["processor"]
    return info


# --------------------------------------------------------------------------
# Peak memory sampling
# --------------------------------------------------------------------------

class PeakSampler:
    """Sample process RSS and device VRAM on a background thread.

    ``peak_ram_mb`` is the maximum resident set of *this* process while the
    workload runs. ``peak_vram_mb`` is the maximum device memory in use across
    GPUs at sample time; it stays ``None`` when ``nvidia-smi`` is absent.
    """

    def __init__(self, interval_s: float = 0.02) -> None:
        self.interval_s = interval_s
        self.peak_ram_mb: float | None = None
        self.peak_vram_mb: float | None = None
        self.samples = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc = None
        try:
            import psutil

            self._proc = psutil.Process()
        except ImportError:
            self._proc = None

    def _sample_once(self) -> None:
        if self._proc is not None:
            rss = self._proc.memory_info().rss / (1024 * 1024)
            self.peak_ram_mb = rss if self.peak_ram_mb is None else max(self.peak_ram_mb, rss)
        gpus = _nvidia_gpus()
        if gpus:
            used = max(g["used_mb"] for g in gpus)
            self.peak_vram_mb = used if self.peak_vram_mb is None else max(self.peak_vram_mb, used)
        self.samples += 1

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "PeakSampler":
        self._sample_once()
        self._thread = threading.Thread(target=self._loop, name="atlas-peak-sampler", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample_once()


# --------------------------------------------------------------------------
# Workloads
# --------------------------------------------------------------------------

class NumpyMatmulBackend:
    """Deterministic CPU workload: embedding gather + matmul over float32.

    Real arithmetic over real arrays — used to exercise and validate the
    harness when no model weights or CUDA device are available. It is
    deliberately labelled ``synthetic:numpy-matmul`` in the record.
    """

    name = "synthetic:numpy-matmul"

    def __init__(self, vocab: int = 1024, hidden: int = 256, seed: int = 0) -> None:
        import numpy as np

        self._np = np
        rng = np.random.default_rng(seed)
        self.vocab = vocab
        self.hidden = hidden
        self.embed = (rng.standard_normal((vocab, hidden)) * 0.02).astype(np.float32)
        self.proj = (rng.standard_normal((hidden, vocab)) * 0.02).astype(np.float32)

    def prefill(self, prompt_tokens: Sequence[int]) -> Sequence[float]:
        np = self._np
        ids = np.asarray(list(prompt_tokens), dtype=np.int64)
        if ids.size == 0:
            raise ValueError("prompt_tokens must be non-empty")
        x = self.embed[ids].mean(axis=0, keepdims=True)
        return (x @ self.proj)[0]

    def decode_step(self, token_id: int) -> Sequence[float]:
        x = self.embed[int(token_id) % self.vocab]
        return self.proj.T @ x


def _argmax(values: Sequence[float]) -> int:
    best_i, best_v = 0, float(values[0])
    for i in range(1, len(values)):
        v = float(values[i])
        if v > best_v:
            best_i, best_v = i, v
    return best_i


def _default_prompt(n: int, vocab: int, seed: int = 1234) -> list[int]:
    state = seed
    out = []
    for _ in range(n):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        out.append(state % vocab)
    return out


# --------------------------------------------------------------------------
# Benchmark core
# --------------------------------------------------------------------------

@dataclass
class RunResult:
    model: str
    backend: str
    load_ms: float
    ttft_ms: float
    prefill_tps: float
    decode_tps: float | None
    peak_ram_mb: float | None
    peak_vram_mb: float | None
    hardware: dict[str, Any]
    git_sha: str | None
    git_dirty: bool | None
    prompt_tokens: int
    generated_tokens: int
    prefill_ms: float
    decode_ms: float | None
    timestamp: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "model": self.model,
            "backend": self.backend,
            "load_ms": round(self.load_ms, 3),
            "ttft_ms": round(self.ttft_ms, 3),
            "prefill_tps": round(self.prefill_tps, 3),
            "decode_tps": None if self.decode_tps is None else round(self.decode_tps, 3),
            "peak_ram_mb": None if self.peak_ram_mb is None else round(self.peak_ram_mb, 1),
            "peak_vram_mb": None if self.peak_vram_mb is None else round(self.peak_vram_mb, 1),
            "hardware": self.hardware,
            "git_sha": self.git_sha,
            "git_dirty": self.git_dirty,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "prefill_ms": round(self.prefill_ms, 3),
            "decode_ms": None if self.decode_ms is None else round(self.decode_ms, 3),
            "timestamp": self.timestamp,
        }


def run_benchmark(
    factory: Callable[[], Backend],
    *,
    prompt_tokens: Sequence[int],
    max_new_tokens: int = 16,
    model: str = "unknown",
    backend_name: str | None = None,
    hardware: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> RunResult:
    """Measure one load + prefill + decode run of ``factory()``.

    ``ttft_ms`` runs from the start of prefill to the first generated token
    (load is reported separately). ``prefill_tps`` covers the prefill call
    only. ``decode_tps`` covers steps 2..N of generation and is ``None`` when
    fewer than two tokens were produced.
    """
    if not prompt_tokens:
        raise ValueError("prompt_tokens must be non-empty")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    hardware = hardware if hardware is not None else collect_hardware()
    provenance = provenance if provenance is not None else git_provenance()

    with PeakSampler() as sampler:
        t_load0 = time.perf_counter()
        backend = factory()
        load_ms = (time.perf_counter() - t_load0) * 1000.0

        t_start = time.perf_counter()
        logits = backend.prefill(prompt_tokens)
        t_prefill = time.perf_counter()
        prefill_ms = (t_prefill - t_start) * 1000.0
        if prefill_ms <= 0:
            raise RuntimeError("prefill timing collapsed to zero")

        token = _argmax(logits)
        generated = 1
        t_first = time.perf_counter()
        ttft_ms = (t_first - t_start) * 1000.0

        for _ in range(max_new_tokens - 1):
            logits = backend.decode_step(token)
            token = _argmax(logits)
            generated += 1
        t_end = time.perf_counter()

    decode_ms = (t_end - t_first) * 1000.0 if generated > 1 else None
    decode_tps = None
    if decode_ms is not None and decode_ms > 0:
        decode_tps = (generated - 1) / (decode_ms / 1000.0)

    return RunResult(
        model=model,
        backend=backend_name or getattr(backend, "name", type(backend).__name__),
        load_ms=load_ms,
        ttft_ms=ttft_ms,
        prefill_tps=len(prompt_tokens) / (prefill_ms / 1000.0),
        decode_tps=decode_tps,
        peak_ram_mb=sampler.peak_ram_mb,
        peak_vram_mb=sampler.peak_vram_mb,
        hardware=hardware,
        git_sha=provenance.get("git_sha"),
        git_dirty=provenance.get("git_dirty"),
        prompt_tokens=len(prompt_tokens),
        generated_tokens=generated,
        prefill_ms=prefill_ms,
        decode_ms=decode_ms,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(results: Sequence[RunResult]) -> str:
    hw = results[0].hardware
    gpus = hw.get("gpus") or []
    gpu_desc = "; ".join(
        f"{g['name']} ({_fmt(g.get('total_mb'), 0)} MB)" for g in gpus
    ) or "none detected"
    lines = [
        "# Whisper ATLAS benchmark",
        "",
        f"- Schema: `{SCHEMA}`",
        f"- Hardware: {hw.get('os')}, {_fmt(hw.get('cpu_logical'))} logical CPUs, "
        f"{_fmt(hw.get('total_ram_mb'), 1)} MB RAM, GPUs: {gpu_desc}",
        f"- Git SHA: `{results[0].git_sha or 'unavailable'}`"
        f" (dirty: {_fmt(results[0].git_dirty)})",
        f"- Timestamp: {results[0].timestamp}",
        "",
        "| Run | Model | Backend | Load ms | TTFT ms | Prefill tok/s | Decode tok/s | Peak RAM MB | Peak VRAM MB |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(results, start=1):
        lines.append(
            f"| {i} | {r.model} | {r.backend} | {_fmt(r.load_ms)} | {_fmt(r.ttft_ms)} | "
            f"{_fmt(r.prefill_tps)} | {_fmt(r.decode_tps)} | "
            f"{_fmt(r.peak_ram_mb, 1)} | {_fmt(r.peak_vram_mb, 1)} |"
        )
    return "\n".join(lines) + "\n"


def build_report(results: Sequence[RunResult]) -> dict[str, Any]:
    if not results:
        raise ValueError("at least one result is required")
    return {
        "schema": SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hardware": results[0].hardware,
        "git_sha": results[0].git_sha,
        "git_dirty": results[0].git_dirty,
        "runs": [r.as_dict() for r in results],
        "markdown": render_markdown(results),
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Whisper ATLAS reproducible benchmark harness")
    parser.add_argument("--repeat", type=int, default=1, help="repetitions (default 1)")
    parser.add_argument("--prompt-tokens", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--vocab", type=int, default=1024)
    parser.add_argument("--model", default="synthetic:numpy-matmul")
    parser.add_argument("--json", dest="json_path", default=None)
    parser.add_argument("--markdown", dest="markdown_path", default=None)
    args = parser.parse_args(argv)

    if args.repeat < 1:
        parser.error("--repeat must be >= 1")
    if args.prompt_tokens < 1 or args.max_new_tokens < 1:
        parser.error("token counts must be >= 1")

    try:
        import numpy as np  # noqa: F401
    except ImportError:
        print("ERROR: numpy is required for the built-in workload", file=sys.stderr)
        return 2

    hardware = collect_hardware()
    provenance = git_provenance(ROOT)
    prompt = _default_prompt(args.prompt_tokens, args.vocab)

    results: list[RunResult] = []
    for i in range(args.repeat):
        result = run_benchmark(
            lambda: NumpyMatmulBackend(vocab=args.vocab, hidden=args.hidden),
            prompt_tokens=prompt,
            max_new_tokens=args.max_new_tokens,
            model=args.model,
            hardware=hardware,
            provenance=provenance,
        )
        results.append(result)
        print(
            f"run {i + 1}/{args.repeat}: load={result.load_ms:.2f}ms "
            f"ttft={result.ttft_ms:.2f}ms prefill={result.prefill_tps:.1f}tok/s "
            f"decode={_fmt(result.decode_tps, 1)}tok/s",
            file=sys.stderr,
        )

    report = build_report(results)
    print(report["markdown"])

    if args.json_path:
        path = Path(args.json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {path}")
    if args.markdown_path:
        path = Path(args.markdown_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report["markdown"], encoding="utf-8")
        print(f"wrote {path}")

    missing = [f for f in REQUIRED_FIELDS if f not in report["runs"][0]]
    if missing:
        print(f"ERROR: report missing fields: {missing}", file=sys.stderr)
        return 1
    print(f"{PASS_TOKEN} ({len(results)} run(s), schema {SCHEMA})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
