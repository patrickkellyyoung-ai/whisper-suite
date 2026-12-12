"""ATLAS-093: execution preflight gate.

Runs every cheap, memory-light check that can reject a doomed model run
BEFORE any heavy allocation (no tensor loading, no mmap of weights, no
model construction):

  1. Source integrity - path exists, is non-empty, and (optionally)
     matches an expected sha256 computed with streaming 64 KiB reads.
  2. Architecture validation - the arch (explicit, or read from a small
     HF ``config.json``) is in the known set.
  3. Tokenizer check - tokenizer assets present (``tokenizer.json`` /
     ``tokenizer.model`` / ``tokenizer_config.json``). Embedding-only
     runs may downgrade this to a warning via ``require_tokenizer=False``.
  4. Backend check - CPU always available; CUDA probed (injectable for
     tests) via torch when not injected.
  5. Memory budget - estimated model bytes scaled by a headroom factor
     (plus explicit KV-cache bytes) must fit available RAM, and VRAM
     when the CUDA backend is requested. RAM is probed via
     ``os.sysconf`` by default and is injectable for tests.

`run_preflight` never raises for a failed check - it returns a
`PreflightReport` whose `ok` is False and whose `blockers` name every
failed error-severity check. Callers gate execution with
`assert_runnable(report)`, which raises `PreflightBlockedError` listing
all blockers. Warnings never block.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

KNOWN_ARCHITECTURES = frozenset({"llama", "qwen2", "qwen", "mistral", "gemma", "phi3"})
TOKENIZER_ASSETS = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")
_HASH_CHUNK = 64 * 1024


class PreflightBlockedError(RuntimeError):
    """Raised by assert_runnable when the preflight report has blockers."""

    def __init__(self, report: "PreflightReport"):
        self.report = report
        names = ", ".join(c.name for c in report.blockers)
        super().__init__(f"preflight blocked ({names}); refusing to allocate model runtime")


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str
    severity: str = "error"  # "error" blocks; "warning" never blocks

    def __post_init__(self) -> None:
        if self.severity not in ("error", "warning"):
            raise ValueError(f"severity must be 'error' or 'warning', got {self.severity!r}")


@dataclass
class PreflightReport:
    source_path: str
    architecture: str | None
    backend: str
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.blockers

    @property
    def blockers(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.ok and c.severity == "error"]

    @property
    def warnings(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.ok and c.severity == "warning"]

    def by_name(self, name: str) -> CheckResult | None:
        for c in self.checks:
            if c.name == name:
                return c
        return None

    def summary(self) -> str:
        lines = [f"preflight {'OK' if self.ok else 'BLOCKED'} arch={self.architecture} "
                 f"backend={self.backend} source={self.source_path}"]
        for c in self.checks:
            mark = "ok" if c.ok else ("BLOCK" if c.severity == "error" else "warn")
            lines.append(f"  [{mark}] {c.name}: {c.detail}")
        return "\n".join(lines)


def assert_runnable(report: PreflightReport) -> PreflightReport:
    """Gate execution: raise PreflightBlockedError if any blocker failed."""
    if not report.ok:
        raise PreflightBlockedError(report)
    return report


# ---------------------------------------------------------------------------
# Probes (injectable; defaults are cheap and allocation-light)
# ---------------------------------------------------------------------------
def _available_ram_bytes() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")  # type: ignore[attr-defined]
    except (AttributeError, OSError, ValueError):
        return None


def _cuda_probe() -> tuple[bool, int]:
    """(available, device_count) via torch if importable; else (False, 0)."""
    try:
        import torch  # noqa: PLC0415 - optional dependency, probed lazily
    except Exception:
        return False, 0
    try:
        return bool(torch.cuda.is_available()), int(torch.cuda.device_count())
    except Exception:
        return False, 0


def _sha256_streaming(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _detect_architecture(source: Path, explicit: str | None) -> str | None:
    if explicit:
        return explicit.strip().lower() or None
    candidates: list[Path] = []
    if source.is_dir():
        candidates.append(source / "config.json")
    elif source.parent.name:
        candidates.append(source.parent / "config.json")
    for cfg in candidates:
        if cfg.is_file():
            try:
                data = json.loads(cfg.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            arch = data.get("model_type") or data.get("architectures", [None])[0] if isinstance(data, dict) else None
            if isinstance(arch, str) and arch.strip():
                return arch.strip().lower()
    return None


def _tokenizer_present(source: Path) -> bool:
    dirs = [source] if source.is_dir() else [source.parent]
    return any((d / name).is_file() for d in dirs for name in TOKENIZER_ASSETS)


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------
def run_preflight(
    source_path: str | Path,
    *,
    architecture: str | None = None,
    backend: str = "cpu",
    require_tokenizer: bool = True,
    expected_sha256: str | None = None,
    estimated_model_bytes: int | None = None,
    kv_cache_bytes: int = 0,
    ram_headroom_factor: float = 1.5,
    available_ram_bytes: int | None = None,
    available_vram_bytes: int | None = None,
    cuda_available: bool | None = None,
    cuda_device_count: int | None = None,
    known_architectures: frozenset[str] = KNOWN_ARCHITECTURES,
) -> PreflightReport:
    """Run all preflight checks without loading the model.

    Failed checks never raise here; inspect `report.ok` / `report.blockers`
    or call `assert_runnable(report)` to gate execution.
    """
    source = Path(source_path)
    backend = (backend or "cpu").strip().lower()
    report = PreflightReport(source_path=str(source), architecture=None, backend=backend)
    checks = report.checks

    # 1. Source integrity (stat + optional streaming hash; never loads tensors).
    if not source.exists():
        checks.append(CheckResult("source_integrity", False, f"source does not exist: {source}"))
        source_ok = False
    elif source.is_dir():
        payloads = [p for p in source.rglob("*") if p.is_file()]
        total = sum(p.stat().st_size for p in payloads)
        checks.append(CheckResult(
            "source_integrity", bool(payloads) and total > 0,
            f"directory with {len(payloads)} files, {total} bytes"))
        source_ok = bool(payloads) and total > 0
    else:
        size = source.stat().st_size
        checks.append(CheckResult("source_integrity", size > 0, f"file of {size} bytes"))
        source_ok = size > 0
        if source_ok and expected_sha256:
            actual = _sha256_streaming(source)
            match = actual.lower() == expected_sha256.strip().lower()
            checks.append(CheckResult(
                "source_sha256", match,
                f"sha256 {'matches' if match else 'MISMATCH'} (expected {expected_sha256.strip().lower()[:12]}…, got {actual[:12]}…)"))

    # 2. Architecture validation.
    detected = _detect_architecture(source, architecture) if source_ok else architecture
    report.architecture = detected
    if detected is None:
        checks.append(CheckResult("architecture", False, "no architecture specified and none found in config.json"))
    else:
        known = detected in known_architectures
        checks.append(CheckResult(
            "architecture", known,
            f"architecture '{detected}' {'is known' if known else 'is NOT in the known set ' + str(sorted(known_architectures))}"))

    # 3. Tokenizer check.
    if _tokenizer_present(source):
        checks.append(CheckResult("tokenizer", True, "tokenizer assets present"))
    elif require_tokenizer:
        checks.append(CheckResult("tokenizer", False,
                                  f"none of {TOKENIZER_ASSETS} found (set require_tokenizer=False for embedding-only runs)"))
    else:
        checks.append(CheckResult("tokenizer", False,
                                  "no tokenizer assets bundled; embedding-only mode", severity="warning"))

    # 4. Backend check.
    if backend == "cpu":
        checks.append(CheckResult("backend", True, "CPU backend always available"))
    elif backend == "cuda":
        if cuda_available is None:
            cuda_available, probed_count = _cuda_probe()
            if cuda_device_count is None:
                cuda_device_count = probed_count
        count = cuda_device_count if cuda_device_count is not None else (1 if cuda_available else 0)
        checks.append(CheckResult(
            "backend", bool(cuda_available),
            f"CUDA available={bool(cuda_available)} devices={count}"))
    else:
        checks.append(CheckResult("backend", False, f"unknown backend {backend!r} (want 'cpu' or 'cuda')"))

    # 5. Memory budget (RAM always; VRAM when CUDA requested). Runs BEFORE
    #    any allocation because it only needs the estimate + probes.
    if estimated_model_bytes is None:
        checks.append(CheckResult("memory_budget", True,
                                  "no size estimate supplied; budget check skipped", severity="warning"))
    else:
        if estimated_model_bytes < 0 or kv_cache_bytes < 0 or not math.isfinite(ram_headroom_factor) or ram_headroom_factor < 1.0:
            checks.append(CheckResult("memory_budget", False,
                                      f"invalid budget inputs: est={estimated_model_bytes} kv={kv_cache_bytes} factor={ram_headroom_factor}"))
        else:
            required_ram = math.ceil(estimated_model_bytes * ram_headroom_factor) + kv_cache_bytes
            avail_ram = available_ram_bytes if available_ram_bytes is not None else _available_ram_bytes()
            if avail_ram is None:
                checks.append(CheckResult("memory_budget", True,
                                          f"required RAM {required_ram} bytes (system probe unavailable; skipping)",
                                          severity="warning"))
            else:
                ram_ok = required_ram <= avail_ram
                checks.append(CheckResult(
                    "memory_budget", ram_ok,
                    f"required RAM {required_ram} bytes (est {estimated_model_bytes} x{ram_headroom_factor} + KV {kv_cache_bytes}) "
                    f"vs available {avail_ram}"))
                if backend == "cuda" and ram_ok:
                    required_vram = math.ceil(estimated_model_bytes * ram_headroom_factor) + kv_cache_bytes
                    if available_vram_bytes is None:
                        checks.append(CheckResult("vram_budget", True,
                                                  f"required VRAM {required_vram} bytes (no GPU probe supplied; skipping)",
                                                  severity="warning"))
                    else:
                        vram_ok = required_vram <= available_vram_bytes
                        checks.append(CheckResult(
                            "vram_budget", vram_ok,
                            f"required VRAM {required_vram} bytes vs available {available_vram_bytes}"))
    return report


__all__ = [
    "KNOWN_ARCHITECTURES",
    "TOKENIZER_ASSETS",
    "CheckResult",
    "PreflightBlockedError",
    "PreflightReport",
    "assert_runnable",
    "run_preflight",
]
