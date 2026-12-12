"""ATLAS-057: release build for the Rust `atlas_core` crate.

Runs `cargo build --release` in atlas_core/, copies the produced cdylib
(atlas_core.dll on Windows, libatlas_core.so on Linux, libatlas_core.dylib on
macOS) into atlas/_native/, then proves the copy is loadable by opening it
with ctypes. Exits non-zero on any failure; nothing is faked.

    python scripts/build_atlas_core.py            -> build, copy, verify
    python scripts/build_atlas_core.py --no-build -> copy + verify existing artifact
"""
from __future__ import annotations

import argparse
import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRATE = ROOT / "atlas_core"
NATIVE_DIR = ROOT / "atlas" / "_native"


def release_dir() -> Path:
    """Resolve the release output dir via cargo metadata (workspace-aware)."""
    cargo = shutil.which("cargo")
    if cargo is None:
        raise SystemExit("ERROR: cargo not found on PATH")
    proc = subprocess.run(
        [cargo, "metadata", "--no-deps", "--format-version", "1",
         "--manifest-path", str(CRATE / "Cargo.toml")],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        raise SystemExit(f"ERROR: cargo metadata failed: {proc.stderr}")
    import json
    target_dir = Path(json.loads(proc.stdout)["target_directory"])
    return target_dir / "release"


def artifact_name() -> str:
    if sys.platform.startswith("win"):
        return "atlas_core.dll"
    if sys.platform == "darwin":
        return "libatlas_core.dylib"
    return "libatlas_core.so"


def run_cargo_build() -> None:
    cargo = shutil.which("cargo")
    if cargo is None:
        raise SystemExit("ERROR: cargo not found on PATH")
    proc = subprocess.run(
        [cargo, "build", "--release"],
        cwd=str(CRATE),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"ERROR: cargo build --release failed (exit {proc.returncode})")


def copy_artifact() -> Path:
    src = release_dir() / artifact_name()
    if not src.is_file():
        raise SystemExit(f"ERROR: expected artifact missing: {src}")
    NATIVE_DIR.mkdir(parents=True, exist_ok=True)
    dst = NATIVE_DIR / src.name
    shutil.copy2(src, dst)
    if dst.stat().st_size == 0:
        raise SystemExit(f"ERROR: copied artifact is empty: {dst}")
    return dst


def verify_loadable(path: Path) -> None:
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as exc:
        raise SystemExit(f"ERROR: artifact is not loadable: {path}: {exc}")
    if lib is None:
        raise SystemExit(f"ERROR: ctypes returned no handle for {path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-build", action="store_true",
                    help="skip cargo build; copy and verify existing release artifact")
    args = ap.parse_args(argv)

    if not args.no_build:
        run_cargo_build()
    dst = copy_artifact()
    verify_loadable(dst)
    print(f"ATLAS_057_BUILD OK: {dst} ({dst.stat().st_size} bytes) loadable via ctypes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
