"""Cross-target Rust build plans using Whisper's shared target registry.

Configuration does not install target libraries/linkers or claim cross-builds
passed. WASM plans require a backend emitting meaningful cdylib exports.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import subprocess

from whisper_lang.codegen.target import default_registry, host_triple

_TRIPLES = {
    "windows": "{arch}-pc-windows-msvc",
    "linux": "{arch}-unknown-linux-gnu",
    "macos": "{arch}-apple-darwin",
    "wasm32": "wasm32-unknown-unknown",
}


@dataclass(frozen=True)
class BuildPlan:
    target: str
    triple: str
    object_format: str
    native_executable: bool
    output: str
    argv: tuple[str, ...]
    cross_target: bool
    requirements: tuple[str, ...]


def build_matrix(source: str | Path, output_dir: str | Path, *,
                 targets=("windows", "linux", "macos", "wasm32"),
                 native_arch: str = "x86_64", release: bool = True) -> tuple[BuildPlan, ...]:
    if native_arch not in {"x86_64", "aarch64"}:
        raise ValueError("native_arch must be x86_64 or aarch64")
    if type(release) is not bool:
        raise ValueError("release must be boolean")
    if isinstance(targets, (str, bytes)):
        raise TypeError("targets must be a sequence of target names")
    names = tuple(targets)
    if not names or len(set(names)) != len(names) or any(name not in _TRIPLES for name in names):
        raise ValueError("targets must be unique names from windows, linux, macos, wasm32")
    source = Path(source).resolve()
    if source.suffix != ".rs":
        raise ValueError("matrix input must be backend-generated .rs source")
    if not source.is_file():
        raise FileNotFoundError(source)
    output_dir = Path(output_dir).resolve()
    registry, host = default_registry(), str(host_triple())
    plans = []
    for name in names:
        triple = _TRIPLES[name].format(arch=native_arch)
        caps = registry.require(triple)
        suffix = ".exe" if name == "windows" else ".wasm" if name == "wasm32" else ""
        output = output_dir / name / (source.stem + suffix)
        argv = ["rustc", str(source), "--target", triple, "-o", str(output)]
        if release:
            argv.append("-O")
        requirements = [f"Rust standard library for {triple}"]
        if caps.native_executable:
            requirements.append(f"linker and system libraries compatible with {triple}")
        else:
            argv.extend(["--crate-type", "cdylib"])
            requirements.append("WASM backend exports and compatible runtime/browser host")
        plans.append(BuildPlan(name, triple, caps.object_format, caps.native_executable,
                               str(output), tuple(argv), triple != host, tuple(requirements)))
    return tuple(plans)


def verify_rustc_targets(plans: tuple[BuildPlan, ...], *, rustc: str = "rustc"):
    """Check compiler-supported names, not whether target libraries are installed."""
    result = subprocess.run([rustc, "--print", "target-list"], capture_output=True,
                            text=True, check=True, timeout=10)
    supported = set(result.stdout.splitlines())
    missing = [plan.triple for plan in plans if plan.triple not in supported]
    if missing:
        raise ValueError("rustc does not support targets: " + ", ".join(missing))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--target", action="append", choices=tuple(_TRIPLES))
    parser.add_argument("--native-arch", choices=("x86_64", "aarch64"), default="x86_64")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--verify-rustc", action="store_true")
    args = parser.parse_args(argv)
    plans = build_matrix(args.source, args.output_dir, targets=args.target or tuple(_TRIPLES),
                         native_arch=args.native_arch, release=not args.debug)
    if args.verify_rustc:
        verify_rustc_targets(plans)
    print(json.dumps({"configuration_only": True, "targets": [asdict(plan) for plan in plans]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
