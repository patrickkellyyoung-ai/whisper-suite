"""WHISP-417: Whisper `pyimport` inspector (`whisper doctor --py`).

Answers "can this environment actually run my pyimports?" — the
interpreter identity, the detected project environment (venv/conda/
uv via WHISP-400), and per-module availability with installed
versions (importlib.metadata first, module ``__version__`` second).
Missing modules come with the actionable remedy from WHISP-408
(``Run: whisper pkg py-add <dist>``). ``run_doctor_py`` returns a
process exit code: 0 when every requested module resolves, 1
otherwise.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from whisper_lang.runtime.py_missing_diag import pypi_name, py_add_command, top_level


@dataclass
class ModuleReport:
    name: str
    found: bool
    version: str | None = None
    location: str | None = None
    remedy: str | None = None


@dataclass
class DoctorReport:
    python_version: str
    executable: str
    prefix: str
    venv_kind: str | None
    venv_prefix: str | None
    modules: list = field(default_factory=list)
    elapsed_ms: float = 0.0

    @property
    def healthy(self) -> bool:
        return all(m.found for m in self.modules)

    @property
    def problems(self) -> list[str]:
        return [f"{m.name}: not installed (Run: {m.remedy})"
                for m in self.modules if not m.found]

    def to_dict(self) -> dict:
        return {
            "python_version": self.python_version,
            "executable": self.executable,
            "prefix": self.prefix,
            "venv": {"kind": self.venv_kind, "prefix": self.venv_prefix},
            "modules": [{"name": m.name, "found": m.found,
                         "version": m.version, "location": m.location,
                         "remedy": m.remedy} for m in self.modules],
            "healthy": self.healthy,
            "problems": self.problems,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


def _dist_version(top: str) -> str | None:
    try:
        return importlib.metadata.version(pypi_name(top))
    except importlib.metadata.PackageNotFoundError:
        return None


def inspect_module(module_name: str) -> ModuleReport:
    top = top_level(module_name)
    try:
        spec = importlib.util.find_spec(top)
    except (ModuleNotFoundError, ValueError, AttributeError):
        spec = None
    if spec is None:
        return ModuleReport(module_name, False, remedy=py_add_command(module_name))
    version = _dist_version(top)
    location = None
    if spec.origin:
        location = spec.origin
    elif spec.submodule_search_locations:
        location = next(iter(spec.submodule_search_locations), None)
    if version is None:
        try:
            mod = importlib.import_module(top)
            version = str(getattr(mod, "__version__", "") or "") or None
        except Exception:
            version = None
    return ModuleReport(module_name, True, version=version, location=location)


def inspect_python(modules=(), *, start_dir=None) -> DoctorReport:
    start = time.perf_counter()
    venv_kind = venv_prefix = None
    try:
        from whisper_lang.runtime.py_venv import detect_env
        env = detect_env(start_dir or Path.cwd())
        if env is not None:
            venv_kind, venv_prefix = env.kind, str(env.prefix)
    except Exception:
        pass  # venv detection is best-effort context, never fatal
    report = DoctorReport(
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}."
                       f"{sys.version_info.micro}",
        executable=sys.executable,
        prefix=sys.prefix,
        venv_kind=venv_kind,
        venv_prefix=venv_prefix,
        modules=[inspect_module(m) for m in modules],
    )
    report.elapsed_ms = (time.perf_counter() - start) * 1000.0
    return report


def format_report(report: DoctorReport) -> str:
    lines = [
        "Whisper pyimport doctor",
        f"  Python      : {report.python_version} ({report.executable})",
        f"  Prefix      : {report.prefix}",
    ]
    if report.venv_kind:
        lines.append(f"  Environment : {report.venv_kind} at {report.venv_prefix}")
    else:
        lines.append("  Environment : (none detected; system interpreter)")
    if report.modules:
        lines.append("  Modules:")
        for m in report.modules:
            if m.found:
                version = f" {m.version}" if m.version else ""
                where = f" [{m.location}]" if m.location else ""
                lines.append(f"    OK      {m.name}{version}{where}")
            else:
                lines.append(f"    MISSING {m.name}  ->  Run: {m.remedy}")
    lines.append(f"  Result      : {'healthy' if report.healthy else 'problems found'}"
                 f" ({report.elapsed_ms:.2f} ms)")
    return "\n".join(lines)


def run_doctor_py(modules=(), *, start_dir=None, out=None, as_json: bool = False) -> int:
    """Print the report (text or JSON); return 0 healthy / 1 problems."""
    report = inspect_python(modules, start_dir=start_dir)
    stream = sys.stdout if out is None else out
    if as_json:
        stream.write(json.dumps(report.to_dict(), indent=2) + "\n")
    else:
        stream.write(format_report(report) + "\n")
    return 0 if report.healthy else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="whisper doctor --py", description="inspect the pyimport environment")
    parser.add_argument("--module", action="append", default=[],
                        help="module to check (repeatable, comma-separated ok)")
    parser.add_argument("--json", action="store_true", help="emit JSON report")
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    modules = []
    for chunk in args.module:
        modules.extend(p.strip() for p in chunk.split(",") if p.strip())
    return run_doctor_py(modules, as_json=args.json)


if __name__ == "__main__":
    raise SystemExit(main())
