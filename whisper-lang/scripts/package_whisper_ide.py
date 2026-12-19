"""Package the optional IDE separately; its compiler must be an external installation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.package_whisper_compiler import MANIFEST, verify_package

LAUNCHER = '''"""Launch the optional IDE using an explicitly separate standalone toolchain."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def configure_toolchain(path):
    toolchain = Path(path).resolve(strict=True)
    if not (toolchain / "whisper_lang" / "cli" / "main.py").is_file():
        raise ValueError("toolchain root must contain the standalone Whisper CLI")
    sys.path[:0] = [str(ROOT), str(toolchain)]
    import whisper_lang
    if not Path(whisper_lang.__file__).resolve().is_relative_to(toolchain):
        raise RuntimeError("Whisper compiler was loaded from a different installation")
    return toolchain

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolchain-root", default=os.environ.get("WHISPER_TOOLCHAIN_ROOT"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    if not args.toolchain_root:
        parser.error("--toolchain-root or WHISPER_TOOLCHAIN_ROOT is required")
    configure_toolchain(args.toolchain_root)
    from ide.server import main as server_main
    return server_main(["--host", args.host, "--port", str(args.port)])

if __name__ == "__main__":
    raise SystemExit(main())
'''


def package_ide(output: Path | str, *, source_root: Path | str = ROOT) -> dict:
    source = Path(source_root).resolve(strict=True)
    ide = source / "ide"
    for name in ("index.html", "server.py", "debug_bridge.py"):
        if not (ide / name).is_file():
            raise FileNotFoundError(f"required optional IDE asset missing: {ide / name}")
    extensions = {".html", ".js", ".css", ".py", ".svg", ".png", ".ico", ".webp"}
    contents = {}
    for path in sorted(ide.rglob("*")):
        if (not path.is_file() or path.suffix.lower() not in extensions or
                any(part in {"__pycache__", ".pytest_cache", "node_modules"} for part in path.parts)):
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(ide.resolve()):
            raise ValueError(f"IDE assets must remain inside the IDE source tree: {path}")
        contents[path.relative_to(source).as_posix()] = path.read_bytes()
    contents["run_whisper_ide.py"] = LAUNCHER.encode("utf-8")
    contents["IDE_INSTALL.txt"] = (
        "Optional Whisper IDE source/assets package. No compiler/runtime source is embedded.\n"
        "Install the separate standalone compiler package and keep it in a permanent directory.\n"
        "Run: python -u run_whisper_ide.py --toolchain-root C:\\path\\to\\compiler --port 11436\n"
        "The existing backend delegates to that installation's canonical CLI/compiler functions.\n"
        "The browser shell is ide\\index.html; backend static-asset serving is not added here.\n"
        "APEX remains optional and unconfigured by default. This package does not claim full\n"
        "browser/debugger/AI acceptance or an Alpha release sign-off.\n"
    ).encode("utf-8")
    manifest = {
        "format": 1, "distribution": "optional-ide", "compiler_embedded": False,
        "external_toolchain_required": True, "apex_required": False,
        "files": {name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                  for name, data in sorted(contents.items())},
    }
    contents[MANIFEST] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=output.name + ".", suffix=".part",
                                     dir=output.parent, delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        with zipfile.ZipFile(staging, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name, data in sorted(contents.items()):
                archive.writestr(name, data)
        verify_package(staging)
        os.replace(staging, output)
    finally:
        if staging.exists():
            staging.unlink()
    return {"output": str(output), "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "bytes": output.stat().st_size, "payload_files": len(manifest["files"]),
            "compiler_embedded": False, "external_toolchain_required": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "whisper-optional-ide.zip")
    parser.add_argument("--source-root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(package_ide(args.output, source_root=args.source_root), indent=2))
    print("WHISP_171_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
