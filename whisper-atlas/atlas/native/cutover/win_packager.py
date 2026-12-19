"""Build and verify a pure-Python Windows wheel and adjacent launcher for ATLAS."""
from __future__ import annotations

import base64
import hashlib
import json
import re
import sys
import tomllib
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TOKEN = "ATLAS3-188-R2_OK"
DATA_SUFFIXES = {".py", ".json", ".toml", ".wgsl", ".cu", ".md", ".txt"}
FORBIDDEN_NAMES = {"llama-server", "llama-server.exe", "llama-cli", "llama-cli.exe"}


class PackageError(RuntimeError):
    pass


def _record_hash(data: bytes) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")


def distribution_metadata(root: Path = ROOT) -> tuple[str, str, str]:
    try:
        config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        project = config["project"]
        name, version = str(project["name"]), str(project["version"])
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise PackageError(f"invalid project metadata: {exc}") from exc
    return name, version, re.sub(r"[-_.]+", "_", name).lower()


def collect_package_files(root: Path = ROOT) -> list[tuple[Path, str]]:
    root = Path(root).resolve()
    package = root / "atlas"
    if not package.is_dir():
        raise PackageError(f"atlas package directory is missing: {package}")
    files = []
    for path in package.rglob("*"):
        if path.is_symlink() or not path.is_file() or path.suffix.lower() not in DATA_SUFFIXES:
            continue
        relative = path.relative_to(root).as_posix()
        if any(part.casefold() in {"__pycache__", ".git", "target", "dist"} for part in PurePosixPath(relative).parts):
            continue
        if path.name.casefold() in FORBIDDEN_NAMES:
            raise PackageError(f"forbidden legacy runtime in wheel input: {relative}")
        files.append((path, relative))
    names = {relative for _, relative in files}
    if "atlas/__init__.py" not in names or "atlas/__main__.py" not in names:
        raise PackageError("wheel input is missing the ATLAS package or CLI entry point")
    return sorted(files, key=lambda pair: pair[1])


def _zip_write(archive: zipfile.ZipFile, name: str, data: bytes) -> None:
    info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    archive.writestr(info, data)


def build_wheel(root: Path = ROOT, output_dir: Path | None = None) -> Path:
    """Create a deterministic py3-none-any wheel from Python and text package sources."""
    root = Path(root).resolve()
    output = Path(output_dir or root / "dist" / "windows").resolve()
    if output == root or root not in output.parents:
        raise PackageError("wheel output must be a child of the project root")
    output.mkdir(parents=True, exist_ok=True)
    name, version, normalized = distribution_metadata(root)
    dist_info = f"{normalized}-{version}.dist-info"
    filename = f"{normalized}-{version}-py3-none-any.whl"
    files = collect_package_files(root)
    metadata = (f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
                "Requires-Python: >=3.10\n\nWhisper ATLAS pure Python distribution.\n").encode()
    wheel_metadata = b"Wheel-Version: 1.0\nGenerator: atlas-win-packager\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    records = []
    target = output / filename
    with zipfile.ZipFile(target, "w") as archive:
        for path, relative in files:
            data = path.read_bytes()
            _zip_write(archive, relative, data)
            records.append(f"{relative},sha256={_record_hash(data)},{len(data)}\n")
        for relative, data in ((f"{dist_info}/METADATA", metadata), (f"{dist_info}/WHEEL", wheel_metadata)):
            _zip_write(archive, relative, data)
            records.append(f"{relative},sha256={_record_hash(data)},{len(data)}\n")
        record_name = f"{dist_info}/RECORD"
        records.append(f"{record_name},,\n")
        _zip_write(archive, record_name, "".join(records).encode("utf-8"))
    return target


def launcher_text() -> str:
    return ("@echo off\r\n"
            "setlocal\r\n"
            "set \"ATLAS_PYTHON=python\"\r\n"
            "if exist \"%~dp0.venv\\Scripts\\python.exe\" set \"ATLAS_PYTHON=%~dp0.venv\\Scripts\\python.exe\"\r\n"
            "\"%ATLAS_PYTHON%\" -m atlas %*\r\n"
            "exit /b %ERRORLEVEL%\r\n")


def write_launcher(output_dir: Path) -> Path:
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    launcher = output_dir / "atlas.cmd"
    launcher.write_text(launcher_text(), encoding="utf-8", newline="")
    return launcher


def audit_wheel(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file() or not zipfile.is_zipfile(path):
        raise PackageError("wheel is missing or not a ZIP archive")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise PackageError("wheel contains duplicate paths")
        for name in names:
            pure = PurePosixPath(name)
            if pure.is_absolute() or ".." in pure.parts or "\\" in name:
                raise PackageError(f"unsafe wheel path: {name}")
            if pure.name.casefold() in FORBIDDEN_NAMES:
                raise PackageError(f"legacy runtime found in wheel: {name}")
        record_names = [name for name in names if name.endswith(".dist-info/RECORD")]
        if len(record_names) != 1:
            raise PackageError("wheel must contain exactly one RECORD")
        rows = archive.read(record_names[0]).decode("utf-8").splitlines()
        checked = 0
        for row in rows:
            name, digest, size = row.split(",", 2)
            if name == record_names[0]:
                if digest or size:
                    raise PackageError("RECORD self-entry must be unhashed")
                continue
            data = archive.read(name)
            if digest != "sha256=" + _record_hash(data) or int(size) != len(data):
                raise PackageError(f"RECORD integrity mismatch: {name}")
            checked += 1
        if checked != len(names) - 1:
            raise PackageError("RECORD does not cover every wheel member")
        return {"ok": True, "wheel": path.name, "files": checked,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "has_atlas_cli": "atlas/__main__.py" in names}


def build_release(output_dir: Path | None = None) -> dict[str, Any]:
    output = Path(output_dir or ROOT / "dist" / "windows").resolve()
    wheel = build_wheel(output_dir=output)
    launcher = write_launcher(output)
    audit = audit_wheel(wheel)
    return {"ok": audit["ok"], "wheel": str(wheel), "launcher": str(launcher),
            "audit": audit, "python_tag": "py3", "abi_tag": "none", "platform_tag": "any"}


def main() -> int:
    result = build_release()
    print(json.dumps(result, indent=2, sort_keys=True))
    print(TOKEN)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
