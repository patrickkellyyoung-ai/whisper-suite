#!/usr/bin/env bash
# WHISP-709: cross-platform Linux/macOS installer for the Whisper language.
#
# Layout created under --prefix (default: $HOME/.local):
#
#   bin/whisper                 POSIX shell launcher (execs the opted-out python)
#   lib/whisper_lang/...        the installed whisper_lang package
#   install_whisper.json        manifest: format, version, python, platform,
#                               installed_at and a sha256 for every owned file
#
# Modes:
#   (default) --dry-run   print the plan and change nothing
#   --install             install (idempotent), then verify the installed tree
#   --verify-only         re-check an existing install against its manifest
#   --uninstall           remove only manifest-owned files
#
# Exit codes: 0 ok, 2 preflight/usage error, 3 refused (drift without --force),
#             4 verification failed.
#
# The bash layer only parses arguments and resolves the platform/python; all
# file work (copying, hashing, manifests, drift checks, version validation) is
# done by the embedded Python engine below so behaviour is identical on Linux
# and macOS and cannot rely on POSIX utilities that some shells lack.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

INSTALLER_VERSION="1.0.0"
MODE="plan"
PREFIX="${WHISPER_PREFIX:-$HOME/.local}"
PYTHON_BIN="${WHISPER_PYTHON:-}"
PLATFORM="auto"
FORCE=0
JSON=0

usage() {
    cat <<'EOF'
install_whisper.sh — install the Whisper programming language (Linux/macOS)

usage: install_whisper.sh [MODE] [options]

modes:
  --dry-run        print the plan and write nothing (default)
  --install        install whisper, then verify the installed tree
  --verify-only    re-check an existing installation against its manifest
  --uninstall      remove only the files this installer owns

options:
  --prefix DIR     install prefix (default: $HOME/.local)
  --python CMD     python interpreter to use (default: python3, then python)
  --platform P     auto (default), linux or darwin; an explicit value lets CI
                   exercise the POSIX flow on hosts whose uname differs
  --force          reinstall even if owned files were modified after install,
                   or uninstall them anyway
  --json           print one JSON result object to stdout
  -h, --help       show this help
  --version        print the installer version

exit codes: 0 ok, 2 preflight/usage error, 3 refused (modified files),
            4 verification failed
EOF
}

die() {
    printf 'install_whisper: error: %s\n' "$1" >&2
    exit "${2:-2}"
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --install) MODE="install" ;;
        --dry-run) MODE="plan" ;;
        --verify-only) MODE="verify" ;;
        --uninstall) MODE="uninstall" ;;
        --prefix)
            [ "$#" -ge 2 ] || die "--prefix needs a directory argument"
            PREFIX="$2"; shift ;;
        --prefix=*) PREFIX="${1#*=}" ;;
        --python)
            [ "$#" -ge 2 ] || die "--python needs an interpreter argument"
            PYTHON_BIN="$2"; shift ;;
        --python=*) PYTHON_BIN="${1#*=}" ;;
        --platform)
            [ "$#" -ge 2 ] || die "--platform needs a value"
            PLATFORM="$2"; shift ;;
        --platform=*) PLATFORM="${1#*=}" ;;
        --force) FORCE=1 ;;
        --json) JSON=1 ;;
        -h|--help) usage; exit 0 ;;
        --version) printf 'install_whisper %s\n' "$INSTALLER_VERSION"; exit 0 ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
    shift
done

# --- platform -------------------------------------------------------------------
UNAME_S="$(uname -s 2>/dev/null || echo unknown)"
if [ "$PLATFORM" = "auto" ]; then
    case "$UNAME_S" in
        Linux*) PLATFORM="linux" ;;
        Darwin*) PLATFORM="darwin" ;;
    esac
fi
case "$PLATFORM" in
    linux|darwin) : ;;
    auto) die "unsupported platform: $UNAME_S (this installer supports Linux and macOS; use --platform only for CI parity)" 2 ;;
    *) die "unsupported platform: $PLATFORM (supported: Linux, macOS; override with --platform linux|darwin for CI)" 2 ;;
esac

# --- source tree ----------------------------------------------------------------
[ -f "$SRC_ROOT/whisper_lang/__init__.py" ] \
    || die "source tree incomplete: $SRC_ROOT/whisper_lang/__init__.py is missing"
[ -f "$SRC_ROOT/whisper_lang/cli/main.py" ] \
    || die "source tree incomplete: $SRC_ROOT/whisper_lang/cli/main.py is missing"

# --- python ---------------------------------------------------------------------
if [ -z "$PYTHON_BIN" ]; then
    PYTHON_BIN="$(command -v python3 || true)"
fi
if [ -z "$PYTHON_BIN" ]; then
    PYTHON_BIN="$(command -v python || true)"
fi
[ -n "$PYTHON_BIN" ] || die "no Python interpreter found; install python3 or pass --python CMD"
"$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' \
    || die "Python >= 3.10 required; $PYTHON_BIN is $( "$PYTHON_BIN" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))' 2>/dev/null || echo unknown )"

# --- engine ---------------------------------------------------------------------
"$PYTHON_BIN" - "$MODE" "$SRC_ROOT" "$PREFIX" "$PYTHON_BIN" "$PLATFORM" \
    "$FORCE" "$JSON" "$INSTALLER_VERSION" "$UNAME_S" <<'PYEOF'
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

(
    mode,
    src_root,
    prefix,
    python_bin,
    platform,
    force,
    as_json,
    installer_version,
    uname,
) = sys.argv[1:10]

src_root = Path(src_root).resolve()
prefix = Path(prefix).expanduser().resolve()
force = force == "1"
as_json = as_json == "1"

FORMAT = "whisp-install-manifest-v1"
MANIFEST_NAME = "install_whisper.json"
SKIP_DIRS = {"__pycache__", ".git", ".mypy_cache", ".pytest_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo"}
MIN_FREE_BYTES = 50 * 1024 * 1024

LAUNCHER = """#!/usr/bin/env bash
# Whisper launcher installed by install_whisper.sh (WHISP-709).
# Override the interpreter with WHISPER_PYTHON if you move this install.
set -euo pipefail
PREFIX="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${WHISPER_PYTHON:-__PYTHON__}"
exec "$PY" -c 'import sys; sys.path.insert(0, sys.argv.pop(1)); from whisper_lang.cli.main import main; raise SystemExit(main())' "$PREFIX/lib" "$@"
"""


def say(message):
    if not as_json:
        print(message)


def fail(problems, code=4):
    for problem in problems:
        print(f"install_whisper: {problem}", file=sys.stderr)
    if as_json:
        print(json.dumps(result(problems=problems), indent=2))
    sys.exit(code)


def result(**overrides):
    payload = {
        "ok": not overrides.get("problems"),
        "mode": MODE_LABEL[mode],
        "format": FORMAT,
        "installer_version": installer_version,
        "platform": platform,
        "uname": uname,
        "prefix": str(prefix),
        "python": python_bin,
        "host_python": sys.version.split()[0],
        "version": None,
        "files": 0,
        "bytes": 0,
        "manifest": str(prefix / MANIFEST_NAME),
        "checks": [],
        "problems": [],
    }
    payload.update(overrides)
    return payload


MODE_LABEL = {
    "plan": "dry-run",
    "install": "install",
    "verify": "verify",
    "uninstall": "uninstall",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_files(root: Path):
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix in SKIP_SUFFIXES:
            continue
        files.append(path)
    return files


def read_version(root: Path) -> str:
    text = (root / "whisper_lang" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    if not match:
        fail([f"cannot determine version from {root / 'whisper_lang' / '__init__.py'}"], 2)
    return match.group(1)


def installed_version(lib: Path):
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from whisper_lang import __version__; print(__version__)"
    )
    proc = subprocess.run([python_bin, "-c", code, str(lib)],
                          capture_output=True, text=True)
    return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()


def load_manifest():
    path = prefix / MANIFEST_NAME
    if not path.is_file():
        return None, None
    try:
        return path, json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        fail([f"manifest unreadable: {exc}"], 3)


def drift(manifest) -> list:
    problems = []
    for rel, digest in sorted((manifest.get("files") or {}).items()):
        target = prefix / rel
        if not target.is_file():
            problems.append(f"missing owned file: {rel}")
        elif sha256(target) != digest:
            problems.append(f"modified owned file: {rel}")
    return problems


# --- plan -----------------------------------------------------------------------
package = src_root / "whisper_lang"
files = package_files(package)
total_bytes = sum(path.stat().st_size for path in files if path.is_file())
version = read_version(src_root)

if mode == "plan":
    try:
        free = shutil.disk_usage(prefix if prefix.exists() else prefix.parent).free
    except OSError:
        free = None
    if free is not None and free < MIN_FREE_BYTES:
        fail([f"not enough free disk under {prefix.parent}: {free} bytes"], 2)
    if prefix.exists() and not prefix.is_dir():
        fail([f"prefix exists and is not a directory: {prefix}"], 2)

    say(f"mode: dry-run (nothing will be written)")
    say(f"platform: {platform} ({uname})")
    say(f"prefix: {prefix}")
    say(f"python: {python_bin} ({sys.version.split()[0]})")
    say(f"whisper version: {version}")
    say(f"files: {len(files)} ({total_bytes} bytes)")
    say(f"free disk: {free if free is None else free // (1024 * 1024)} MiB")
    say("plan:")
    say(f"  + {prefix / 'lib' / 'whisper_lang'}  ({len(files)} files)")
    say(f"  + {prefix / 'bin' / 'whisper'}  (launcher)")
    say(f"  + {prefix / MANIFEST_NAME}  (manifest)")
    say(f"  + prepend {prefix / 'bin'} to PATH to run 'whisper'")
    say(f"install_whisper: OK (dry-run) — whisper {version} would install to {prefix}")
    if as_json:
        print(json.dumps(result(version=version, files=len(files), bytes=total_bytes,
                                free_bytes=free), indent=2))
    sys.exit(0)

# --- install --------------------------------------------------------------------
if mode == "install":
    if prefix.exists() and not prefix.is_dir():
        fail([f"prefix exists and is not a directory: {prefix}"], 2)
    try:
        free = shutil.disk_usage(prefix if prefix.exists() else prefix.parent).free
        if free < MIN_FREE_BYTES:
            fail([f"not enough free disk under {prefix.parent}: {free} bytes"], 2)
    except OSError:
        pass

    _, previous = load_manifest()
    if previous is not None:
        drift_problems = drift(previous)
        if drift_problems and not force:
            fail(drift_problems + ["refusing to overwrite; re-run with --force to reinstall"], 3)
        if drift_problems and force:
            say(f"warning: replacing {len(drift_problems)} modified file(s) (--force)")

    (prefix / "lib").mkdir(parents=True, exist_ok=True)
    (prefix / "bin").mkdir(parents=True, exist_ok=True)
    destination = prefix / "lib" / "whisper_lang"
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(package, destination,
                    ignore=shutil.ignore_patterns(*SKIP_DIRS, *SKIP_SUFFIXES))

    launcher = prefix / "bin" / "whisper"
    launcher.write_text(LAUNCHER.replace("__PYTHON__", python_bin), encoding="utf-8")
    try:
        os.chmod(launcher, 0o755)
    except OSError:
        pass

    owned = {}
    for path in package_files(destination):
        owned[path.relative_to(prefix).as_posix()] = sha256(path)
    owned[launcher.relative_to(prefix).as_posix()] = sha256(launcher)

    manifest = {
        "format": FORMAT,
        "name": "whisper",
        "version": version,
        "installer_version": installer_version,
        "platform": platform,
        "uname": uname,
        "python": python_bin,
        "source": str(src_root),
        "installed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "launcher": launcher.relative_to(prefix).as_posix(),
        "files": owned,
    }
    manifest_path = prefix / MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")

    code, reported, stderr = installed_version(prefix / "lib")
    checks = [f"manifest written: {manifest_path}",
              f"owned files: {len(owned)}"]
    if code != 0 or reported != version:
        fail(checks + [f"installed tree reports version {reported!r} (rc={code}): {stderr}"], 4)
    checks.append(f"version check: whisper {reported}")

    say(f"installed whisper {version} to {prefix} ({len(owned)} files, {total_bytes} bytes)")
    say(f"launcher: {launcher}")
    say(f"manifest: {manifest_path}")
    say(f"verified: whisper {reported}")
    say(f"install_whisper: OK (install) — add {prefix / 'bin'} to PATH")
    if as_json:
        print(json.dumps(result(version=version, files=len(owned), bytes=total_bytes,
                                checks=checks), indent=2))
    sys.exit(0)

# --- verify ---------------------------------------------------------------------
if mode == "verify":
    manifest_path, manifest = load_manifest()
    if manifest is None:
        fail([f"no installation manifest at {prefix / MANIFEST_NAME}"], 4)
    problems = []
    if manifest.get("format") != FORMAT:
        problems.append(f"manifest format {manifest.get('format')!r} != {FORMAT!r}")
    problems.extend(drift(manifest))
    code, reported, stderr = installed_version(prefix / "lib")
    if code != 0:
        problems.append(f"installed tree failed to import (rc={code}): {stderr}")
    elif reported != manifest.get("version"):
        problems.append(
            f"installed version {reported!r} != manifest {manifest.get('version')!r}")
    if problems:
        fail(problems, 4)
    checks = [f"{len(manifest.get('files') or {})} owned files match their sha256",
              f"version check: whisper {reported}"]
    say(f"verify: {checks[0]}")
    say(f"verify: {checks[1]}")
    say(f"install_whisper: OK (verify) — whisper {reported} at {prefix}")
    if as_json:
        print(json.dumps(result(version=manifest.get("version"),
                                files=len(manifest.get("files") or {}),
                                checks=checks), indent=2))
    sys.exit(0)

# --- uninstall ------------------------------------------------------------------
if mode == "uninstall":
    manifest_path, manifest = load_manifest()
    if manifest is None:
        fail([f"no installation manifest at {prefix / MANIFEST_NAME}; nothing to remove"], 4)
    problems = drift(manifest)
    if problems and not force:
        fail(problems + ["refusing to remove modified files; re-run with --force"], 3)
    removed = 0
    for rel in sorted((manifest.get("files") or {}), reverse=True):
        target = prefix / rel
        if target.is_file():
            target.unlink()
            removed += 1
    # Byte-code caches are generated by the version check, not declared owned.
    lib_dir = prefix / "lib"
    if lib_dir.is_dir():
        for cache in sorted(lib_dir.rglob("__pycache__"), key=lambda p: len(p.parts), reverse=True):
            shutil.rmtree(cache, ignore_errors=True)
    # Prune every directory the install created, deepest first, so the
    # prefix is left exactly as it was found.
    for root_dir in (prefix / "lib", prefix / "bin"):
        if not root_dir.is_dir():
            continue
        for directory in sorted(
            (p for p in root_dir.rglob("*") if p.is_dir()),
            key=lambda p: len(p.parts),
            reverse=True,
        ):
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()
        if root_dir.is_dir() and not any(root_dir.iterdir()):
            root_dir.rmdir()
    if manifest_path.is_file():
        manifest_path.unlink()
        removed += 1
    say(f"removed {removed} file(s) from {prefix}")
    say(f"install_whisper: OK (uninstall)")
    if as_json:
        print(json.dumps(result(version=manifest.get("version"), files=removed,
                                checks=[f"removed {removed} files"]), indent=2))
    sys.exit(0)

fail([f"unknown mode: {mode}"], 2)
PYEOF
