"""WHISP-400: auto-detect project `.venv` / conda / uv Python environments.

Used by pyimport v2 to find the interpreter a project intends, in
deterministic precedence order:

1. an already-active environment (``VIRTUAL_ENV``, then ``CONDA_PREFIX``);
2. walking up from the project directory: ``.venv`` then ``venv``
   (classified ``uv`` when its ``pyvenv.cfg``/``uv.lock`` marks it
   uv-managed, else ``venv``);
3. a conda env directory (``conda-meta/`` present) named by
   ``CONDA_PREFIX``, or local ``envs/<name>`` folders under a conda root.

Detection is pure filesystem/env inspection — no interpreter is run
unless ``python_version()`` is called explicitly.
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

_CANDIDATE_DIRS = (".venv", "venv")


class VenvError(ValueError):
    pass


@dataclass(frozen=True)
class PythonEnv:
    kind: str                      # venv | uv | conda
    prefix: Path                   # environment root
    python_exe: Path | None
    name: str = ""
    pyvenv_cfg: dict = field(default_factory=dict)
    source: str = ""               # how it was found (for diagnostics)

    @property
    def is_uv(self) -> bool:
        return self.kind == "uv"

    def scripts_dir(self) -> Path | None:
        if self.python_exe is None:
            return None
        return self.python_exe.parent


def _python_exe(prefix: Path) -> Path | None:
    candidates = [prefix / "Scripts" / "python.exe",
                  prefix / "bin" / "python",
                  prefix / "bin" / "python3"]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _parse_cfg(prefix: Path) -> dict:
    cfg = prefix / "pyvenv.cfg"
    values: dict[str, str] = {}
    if cfg.is_file():
        for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" in line:
                key, _, value = line.partition("=")
                values[key.strip().lower()] = value.strip()
    return values


def _make_env(kind: str, prefix: Path, source: str) -> "PythonEnv":
    prefix = Path(prefix)
    return PythonEnv(kind=kind, prefix=prefix,
                     python_exe=_python_exe(prefix),
                     name=prefix.name,
                     pyvenv_cfg=_parse_cfg(prefix), source=source)


def _is_uv_managed(prefix: Path, project_dir: Path, cfg: dict) -> bool:
    if "uv" in cfg:  # uv writes `uv = <version>` into pyvenv.cfg
        return True
    if (project_dir / "uv.lock").is_file():
        return True
    pyproject = project_dir / "pyproject.toml"
    if pyproject.is_file():
        try:
            text = pyproject.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False
        return "[tool.uv]" in text
    return False


def _from_active(environ: dict) -> "PythonEnv | None":
    venv = environ.get("VIRTUAL_ENV")
    if venv and Path(venv).is_dir():
        prefix = Path(venv)
        cfg = _parse_cfg(prefix)
        kind = "uv" if "uv" in cfg else "venv"
        return PythonEnv(kind, prefix, _python_exe(prefix), prefix.name,
                         cfg, "active VIRTUAL_ENV")
    conda = environ.get("CONDA_PREFIX")
    if conda and Path(conda).is_dir():
        return _make_env("conda", Path(conda), "active CONDA_PREFIX")
    return None


def _walk_up(start: Path):
    current = start.resolve()
    while True:
        yield current
        if current.parent == current:
            return
        current = current.parent


def detect_env(start_dir, environ: dict | None = None) -> "PythonEnv | None":
    """Find the project environment for ``start_dir`` (see module docs)."""
    start = Path(start_dir)
    if not start.is_dir():
        raise VenvError(f"start directory does not exist: {start_dir}")
    env_map = os.environ if environ is None else environ
    active = _from_active(env_map)
    if active is not None:
        return active
    for directory in _walk_up(start):
        for cand_name in _CANDIDATE_DIRS:
            prefix = directory / cand_name
            if prefix.is_dir() and (prefix / "pyvenv.cfg").is_file():
                cfg = _parse_cfg(prefix)
                kind = "uv" if _is_uv_managed(prefix, directory, cfg) else "venv"
                return PythonEnv(kind, prefix, _python_exe(prefix),
                                 prefix.name, cfg,
                                 f"{cand_name} at {directory}")
        # A conda env rooted at this directory (conda-meta present).
        if (directory / "conda-meta").is_dir() and (directory.name not in
                                                    ("envs",) and
                                                    _python_exe(directory)):
            return _make_env("conda", directory, f"conda env at {directory}")
    return None


def find_conda_envs(conda_root) -> list[PythonEnv]:
    """All envs under ``<conda_root>/envs`` plus the base env itself."""
    root = Path(conda_root)
    found: list[PythonEnv] = []
    if (root / "conda-meta").is_dir():
        found.append(_make_env("conda", root, "conda base"))
    envs_dir = root / "envs"
    if envs_dir.is_dir():
        for child in sorted(envs_dir.iterdir()):
            if child.is_dir() and (child / "conda-meta").is_dir():
                found.append(_make_env("conda", child, "conda envs/"))
    return found


def python_version(env: PythonEnv, timeout: float = 15.0) -> str:
    """Run ``<env python> --version`` and parse e.g. ``3.12.4``."""
    if env.python_exe is None:
        raise VenvError(f"no python executable found under {env.prefix}")
    proc = subprocess.run([str(env.python_exe), "--version"],
                          capture_output=True, text=True, timeout=timeout,
                          stdin=subprocess.DEVNULL)
    text = (proc.stdout or proc.stderr).strip()
    parts = text.replace("Python ", "").split()
    if proc.returncode != 0 or not parts:
        raise VenvError(f"{env.python_exe} --version failed: {text[:200]}")
    return parts[0]


def activation_env(env: PythonEnv, base_env: dict | None = None) -> dict:
    """Environment copy with this env activated (PATH prepended)."""
    merged = dict(os.environ if base_env is None else base_env)
    scripts = env.scripts_dir()
    if env.kind == "conda":
        merged["CONDA_PREFIX"] = str(env.prefix)
        merged["CONDA_DEFAULT_ENV"] = env.name or "base"
        merged.pop("VIRTUAL_ENV", None)
    else:
        merged["VIRTUAL_ENV"] = str(env.prefix)
        merged.pop("CONDA_PREFIX", None)
        merged.pop("CONDA_DEFAULT_ENV", None)
    if scripts is not None:
        sep = os.pathsep
        existing = merged.get("PATH", "")
        merged["PATH"] = str(scripts) + (sep + existing if existing else "")
    return merged
