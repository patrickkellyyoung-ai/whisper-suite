"""Binary size and startup-time optimizer for native `.wh` exports (WHISP2-137-R2).

The `.wh` @export functions are emitted to Rust (wh_c_abi.emit_rust) and built as a
cdylib under several rustc profiles. For each profile the optimizer measures:
  * size_bytes     the size of the built library on disk;
  * startup_ms     the median wall time of a fresh Python process that loads the
                   library with ctypes and makes one call (a real cold start);
  * correct        whether every test call matched the Python reference.

`optimize` keeps only correct builds and chooses the smallest one whose startup is
within `startup_budget_ms` (or the smallest overall when no budget is given). If no
build is correct, it raises instead of choosing one.

Profiles are real rustc flags. A profile that rustc rejects is recorded as a failed
build with rustc's message, not silently dropped.

Run `python -I ecosystem\\bin_size_opt.py` for the self-check, which prints WHISP2_137_OK.
"""
from __future__ import annotations

import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "swarm_sdk"
if str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))

import wh_c_abi as abi  # noqa: E402

PASS_TOKEN = "WHISP2_137_OK"
PROFILES = {
    "o2": ["-C", "opt-level=2"],
    "os": ["-C", "opt-level=s"],
    "oz-strip": ["-C", "opt-level=z", "-C", "strip=symbols"],
    "o3": ["-C", "opt-level=3"],
}
CHECK_CALLS = [("add", [3, 4]), ("add", [-5, 9]), ("quotient", [-7, 2]), ("quotient", [7, 0])]
STARTUP_RUNS = 3


class OptimizerError(RuntimeError):
    """Raised when no profile produces a correct build."""


@dataclass
class Variant:
    profile: str
    library: Optional[Path] = None
    size_bytes: int = 0
    startup_ms: float = 0.0
    correct: bool = False
    detail: str = ""


@dataclass
class Report:
    variants: list[Variant] = field(default_factory=list)
    chosen: Optional[Variant] = None


def _rustc() -> str:
    import shutil
    found = shutil.which("rustc")
    if not found:
        raise OptimizerError("rustc was not found on PATH")
    return found


def build_profile(source: str, profile: str, outdir: Path) -> Path:
    """Build the exports under one profile. Raises OptimizerError with rustc's message on failure."""
    if profile not in PROFILES:
        raise OptimizerError(f"unknown profile {profile!r}")
    exports = abi.parse_exports(source)
    outdir.mkdir(parents=True, exist_ok=True)
    rust_path = outdir / f"{profile}.rs"
    lib_path = outdir / f"{profile}_{abi.library_name()}"
    rust_path.write_text(abi.emit_rust(exports), encoding="utf-8")
    run = subprocess.run([_rustc(), "--edition", "2021", "--crate-type", "cdylib", *PROFILES[profile],
                          "-o", str(lib_path), str(rust_path)],
                         capture_output=True, text=True, check=False, timeout=300)
    if run.returncode != 0 or not lib_path.exists():
        tail = "\n".join(run.stderr.strip().splitlines()[-4:])
        raise OptimizerError(f"rustc rejected profile {profile}: {tail}")
    return lib_path


_STARTUP_SNIPPET = (
    "import ctypes, sys\n"
    "lib = ctypes.CDLL(sys.argv[1])\n"
    "fn = getattr(lib, sys.argv[2])\n"
    "fn.argtypes = [ctypes.c_int64, ctypes.c_int64]\n"
    "fn.restype = ctypes.c_int64\n"
    "fn(1, 2)\n"
)


def measure_startup(library: Path, export: str) -> float:
    """Median milliseconds for a fresh Python process to load the library and make one call."""
    samples = []
    for _ in range(STARTUP_RUNS):
        started = time.perf_counter()
        run = subprocess.run([sys.executable, "-I", "-c", _STARTUP_SNIPPET, str(library), export],
                             capture_output=True, text=True, check=False, timeout=120)
        elapsed = (time.perf_counter() - started) * 1000.0
        if run.returncode != 0:
            raise OptimizerError(f"startup probe failed: {run.stderr.strip()[-200:]}")
        samples.append(elapsed)
    return round(statistics.median(samples), 2)


def check_correct(library: Path, exports: list[abi.Export]) -> tuple[bool, str]:
    table = abi.load(library, exports)
    for name, args in CHECK_CALLS:
        exp = next(e for e in exports if e.name == name)
        want = abi.evaluate(exp.tree, dict(zip(exp.params, args)))
        got = table[name](*args)
        if got != want:
            return False, f"{name}{tuple(args)}: got {got}, want {want}"
    return True, f"{len(CHECK_CALLS)} calls matched"


def survey(source: str, outdir: Path, profiles: Optional[list[str]] = None) -> Report:
    exports = abi.parse_exports(source)
    report = Report()
    for profile in profiles or list(PROFILES):
        variant = Variant(profile=profile)
        try:
            lib = build_profile(source, profile, outdir)
            variant.library = lib
            variant.size_bytes = lib.stat().st_size
            variant.correct, variant.detail = check_correct(lib, exports)
            variant.startup_ms = measure_startup(lib, exports[0].name)
        except OptimizerError as exc:
            variant.detail = str(exc)
        report.variants.append(variant)
    return report


def optimize(source: str, outdir: Path, startup_budget_ms: Optional[float] = None,
             profiles: Optional[list[str]] = None) -> Report:
    report = survey(source, outdir, profiles)
    eligible = [v for v in report.variants if v.correct and v.library is not None]
    if startup_budget_ms is not None:
        eligible = [v for v in eligible if v.startup_ms <= startup_budget_ms]
    if not eligible:
        raise OptimizerError("no correct build fits the constraints; see the report variants")
    report.chosen = min(eligible, key=lambda v: (v.size_bytes, v.startup_ms))
    return report


EXPORT_SOURCE = """\
@export
fn add(a: i64, b: i64) -> i64:
    return a + b * 2

@export
fn quotient(a: i64, b: i64) -> i64:
    return a / b
"""


def _self_check() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        report = optimize(EXPORT_SOURCE, Path(tmp) / "builds", profiles=["o2", "oz-strip"])
        assert report.chosen is not None
        assert all(v.correct for v in report.variants if v.library), report.variants
        smallest = min(v.size_bytes for v in report.variants if v.correct)
        assert report.chosen.size_bytes == smallest, (report.chosen, smallest)
    print(PASS_TOKEN + ": native builds measured for size and startup; smallest correct build chosen")


def main(argv: Optional[list[str]] = None) -> int:
    _self_check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
