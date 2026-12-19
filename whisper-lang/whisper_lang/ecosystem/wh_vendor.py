"""Offline vendoring for air-gapped `.wh` builds (`wh vendor`) (WHISP2-128-R2).

A project declares its dependencies in `wh_deps.json`:

  {"dependencies": [
     {"name": "geo_utils", "source": "libs/geo_utils.wh", "sha256": "<64 hex>"}
  ]}

`vendor(project, out)` copies each dependency into `out/vendor/<name>/` and writes
`out/vendor.lock.json` recording every file's SHA-256. It never touches the network.

Refused, by design, before anything is copied:
  * a source that is a URL (contains "://") or an absolute path, since air-gapped
    builds take only local, pinned files;
  * a source that escapes the project directory ("..", or a resolved path outside it);
  * a name that is not a plain identifier, since it becomes a directory name;
  * a missing or malformed sha256, or a file whose hash differs from its pin.

`verify(out)` re-hashes every vendored file against the lock with no network, so a
build can prove its vendored inputs are unchanged. The CLI is:
  wh_vendor.py vendor PROJECT_DIR OUT_DIR
  wh_vendor.py verify OUT_DIR

Run `python -I ecosystem\\wh_vendor.py` for the self-check, which prints WHISP2_128_OK.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Optional

PASS_TOKEN = "WHISP2_128_OK"
MANIFEST = "wh_deps.json"
LOCK = "vendor.lock.json"
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


class VendorError(ValueError):
    """Raised for any dependency that cannot be vendored safely."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(project: Path) -> list[dict]:
    manifest = project / MANIFEST
    if not manifest.exists():
        raise VendorError(f"no {MANIFEST} in {project}")
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise VendorError(f"{MANIFEST} is not valid JSON: {exc}") from exc
    deps = data.get("dependencies") if isinstance(data, dict) else None
    if not isinstance(deps, list):
        raise VendorError(f"{MANIFEST} needs a 'dependencies' list")
    seen = set()
    checked = []
    for dep in deps:
        name = dep.get("name") if isinstance(dep, dict) else None
        source = dep.get("source") if isinstance(dep, dict) else None
        pin = dep.get("sha256") if isinstance(dep, dict) else None
        if not isinstance(name, str) or not _NAME.match(name):
            raise VendorError(f"dependency name {name!r} is not a plain identifier")
        if name in seen:
            raise VendorError(f"dependency {name!r} is declared twice")
        seen.add(name)
        if not isinstance(source, str) or "://" in source:
            raise VendorError(f"{name}: sources must be local paths, not URLs")
        if Path(source).is_absolute() or source.startswith(("/", "\\")):
            raise VendorError(f"{name}: absolute sources are refused")
        resolved = (project / source).resolve()
        if project.resolve() not in resolved.parents:
            raise VendorError(f"{name}: source escapes the project directory")
        if not isinstance(pin, str) or not _SHA.match(pin):
            raise VendorError(f"{name}: sha256 must be 64 lowercase hex characters")
        if not resolved.is_file():
            raise VendorError(f"{name}: source file {source} does not exist")
        checked.append({"name": name, "source": resolved, "sha256": pin, "relative": source})
    return checked


def vendor(project: Path, out: Path) -> dict:
    project = Path(project)
    out = Path(out)
    deps = load_manifest(project)
    for dep in deps:
        actual = sha256_file(dep["source"])
        if actual != dep["sha256"]:
            raise VendorError(f"{dep['name']}: pinned {dep['sha256']} but file is {actual}")
    lock = {"dependencies": []}
    target_root = out / "vendor"
    target_root.mkdir(parents=True, exist_ok=True)
    for dep in deps:
        folder = target_root / dep["name"]
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / dep["source"].name
        shutil.copyfile(dep["source"], target)
        lock["dependencies"].append({
            "name": dep["name"],
            "file": f"vendor/{dep['name']}/{dep['source'].name}",
            "sha256": dep["sha256"],
        })
    (out / LOCK).write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return lock


def verify(out: Path) -> list[str]:
    """Re-hash every vendored file against the lock. Returns problems; empty means intact."""
    out = Path(out)
    lock_path = out / LOCK
    if not lock_path.exists():
        raise VendorError(f"no {LOCK} in {out}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    problems = []
    for entry in lock.get("dependencies", []):
        path = out / entry["file"]
        if not path.is_file():
            problems.append(f"{entry['name']}: vendored file is missing")
        elif sha256_file(path) != entry["sha256"]:
            problems.append(f"{entry['name']}: vendored file changed since it was pinned")
    return problems


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def _self_check() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        project = Path(tmp) / "project"
        lib_text = "fn add_one(n) -> i64:\n    return n + 1\n"
        lib = _write(project / "libs" / "geo_utils.wh", lib_text)
        _write(project / MANIFEST, json.dumps({"dependencies": [{
            "name": "geo_utils", "source": "libs/geo_utils.wh",
            "sha256": sha256_file(lib)}]}))
        out = Path(tmp) / "airgap"
        lock = vendor(project, out)
        assert lock["dependencies"][0]["name"] == "geo_utils", lock
        assert verify(out) == [], verify(out)
        (out / "vendor" / "geo_utils" / "geo_utils.wh").write_text("tampered\n", encoding="utf-8")
        assert verify(out) == ["geo_utils: vendored file changed since it was pinned"]
    print(PASS_TOKEN + ": offline vendoring pins, copies, and verifies .wh dependencies")


def main(argv: Optional[list[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        _self_check()
        return 0
    if len(args) == 3 and args[0] == "vendor":
        lock = vendor(Path(args[1]), Path(args[2]))
        print(f"vendored {len(lock['dependencies'])} dependencies into {args[2]}")
        return 0
    if len(args) == 2 and args[0] == "verify":
        problems = verify(Path(args[1]))
        for problem in problems:
            print(problem)
        return 1 if problems else 0
    raise SystemExit("usage: wh_vendor.py [vendor PROJECT OUT | verify OUT]")


if __name__ == "__main__":
    raise SystemExit(main())
