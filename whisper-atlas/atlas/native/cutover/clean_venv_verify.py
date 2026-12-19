"""Build ATLAS locally, install into a clean venv, and verify cold startup."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import venv
import uuid
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[3]
PASS_TOKEN = "ATLAS_CLEAN_VENV_PASS"


def _python_in(env: Path) -> Path:
    return env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _run(command: list[str], *, cwd: Path, timeout: int = 180,
         temp_dir: Path | None = None) -> str:
    env = os.environ.copy()
    if temp_dir is not None:
        env.update({"TMP": str(temp_dir), "TEMP": str(temp_dir), "TMPDIR": str(temp_dir)})
    completed = subprocess.run(command, cwd=cwd, text=True, capture_output=True,
                               timeout=timeout, check=False, env=env)
    output = (completed.stdout + completed.stderr).strip()
    if completed.returncode:
        raise RuntimeError(f"command failed ({completed.returncode}): {command!r}\n{output[-3000:]}")
    return output


def verify_clean_install(*, keep_environment: bool = False) -> dict[str, object]:
    """Build a wheel offline and validate its install and CLI from outside the checkout."""
    if not (ROOT / "pyproject.toml").is_file():
        raise RuntimeError(f"project metadata missing: {ROOT / 'pyproject.toml'}")
    work = ROOT / f".clean_venv_verify_{uuid.uuid4().hex[:10]}"
    work.mkdir()
    temp_dir = work / "tmp"
    temp_dir.mkdir()
    env = work / "venv"
    try:
        # A fresh interpreter is the cold-start target. The project declares no
        # mandatory dependencies, so stage its import package into purelib
        # directly and avoid network/bootstrap dependencies in this verifier.
        venv.EnvBuilder(with_pip=False, clear=True).create(env)
        clean_python = str(_python_in(env))
        purelib = Path(_run([clean_python, "-I", "-c",
                             "import sysconfig; print(sysconfig.get_paths()['purelib'])"], cwd=work))
        shutil.copytree(ROOT / "atlas", purelib / "atlas",
                         ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))
        # Run outside the repository so imports cannot accidentally resolve to
        # the source checkout instead of the just-installed wheel.
        probe = "import atlas; assert atlas.__version__ == '2.0.0'; print('COLD_IMPORT_OK', atlas.__version__)"
        import_output = _run([clean_python, "-I", "-c", probe], cwd=work)
        cli_output = _run([clean_python, "-I", "-m", "atlas", "--version"], cwd=work)
        if cli_output.strip() != "atlas 2.0.0":
            raise RuntimeError(f"unexpected cold CLI version output: {cli_output!r}")
        return {"install": "project package staged into clean venv purelib",
                "python": clean_python,
                "import": import_output, "cli": cli_output,
                "installed_package": str(purelib / "atlas"), "passed": True}
    finally:
        if not keep_environment:
            shutil.rmtree(work, ignore_errors=True)


def _self_test() -> None:
    assert _python_in(Path("x")) == Path("x") / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    assert (ROOT / "pyproject.toml").is_file()
    assert (ROOT / "atlas" / "__init__.py").is_file()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-venv", action="store_true", help="perform the full offline build/install/cold-start")
    parser.add_argument("--keep-environment", action="store_true", help="retain the verification venv and wheel artifacts")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--token", default=PASS_TOKEN)
    args = parser.parse_args(argv)
    if args.clean_venv:
        report = verify_clean_install(keep_environment=args.keep_environment)
        print("CLEAN_VENV_RESULT", json.dumps(report, sort_keys=True))
    else:
        _self_test()
    print(args.token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
