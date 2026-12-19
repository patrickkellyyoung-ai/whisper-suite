"""WHISP-400 acceptance: .venv/conda/uv auto-detection on fixture trees."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.py_venv import (  # noqa: E402
    VenvError, activation_env, detect_env, find_conda_envs, python_version,
)

IS_WIN = sys.platform.startswith("win")


def _fake_venv(prefix: Path, cfg_extra: str = "") -> Path:
    prefix.mkdir(parents=True, exist_ok=True)
    scripts = prefix / ("Scripts" if IS_WIN else "bin")
    scripts.mkdir(parents=True, exist_ok=True)
    exe_name = "python.exe" if IS_WIN else "python"
    (scripts / exe_name).write_bytes(b"")
    (prefix / "pyvenv.cfg").write_text(
        "home = /usr/bin\nversion = 3.12.4\n" + cfg_extra, encoding="utf-8")
    return prefix


@pytest.fixture()
def clean_env():
    return {}


def test_dotvenv_found_from_nested_dir(tmp_path, clean_env):
    _fake_venv(tmp_path / ".venv")
    nested = tmp_path / "src" / "deep"
    nested.mkdir(parents=True)
    env = detect_env(nested, environ=clean_env)
    assert env is not None and env.kind == "venv"
    assert env.prefix == tmp_path / ".venv"
    assert env.python_exe is not None and env.python_exe.is_file()
    assert env.pyvenv_cfg["version"] == "3.12.4"


def test_venv_fallback_and_nearest_wins(tmp_path, clean_env):
    _fake_venv(tmp_path / "venv")
    env = detect_env(tmp_path, environ=clean_env)
    assert env.kind == "venv" and env.prefix.name == "venv"
    _fake_venv(tmp_path / ".venv")  # .venv preferred in the same directory
    assert detect_env(tmp_path, environ=clean_env).prefix.name == ".venv"
    inner = tmp_path / "sub"
    _fake_venv(inner / ".venv")
    assert detect_env(inner, environ=clean_env).prefix == inner / ".venv"


def test_uv_managed_detection(tmp_path, clean_env):
    _fake_venv(tmp_path / ".venv", cfg_extra="uv = 0.4.0\n")
    env = detect_env(tmp_path, environ=clean_env)
    assert env.kind == "uv" and env.is_uv

    other = tmp_path / "proj2"
    _fake_venv(other / ".venv")
    (other / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    assert detect_env(other, environ=clean_env).kind == "uv"


def test_active_env_precedence(tmp_path, clean_env):
    _fake_venv(tmp_path / ".venv")
    active = _fake_venv(tmp_path / "elsewhere" / "activenv")
    env = detect_env(tmp_path, environ={"VIRTUAL_ENV": str(active)})
    assert env.prefix == active and "active" in env.source


def test_conda_detection_and_listing(tmp_path, clean_env):
    root = tmp_path / "miniconda"
    (root / "conda-meta").mkdir(parents=True)
    scripts = root / ("Scripts" if IS_WIN else "bin")
    scripts.mkdir()
    (scripts / ("python.exe" if IS_WIN else "python")).write_bytes(b"")
    research = root / "envs" / "research"
    (research / "conda-meta").mkdir(parents=True)
    rscripts = research / ("Scripts" if IS_WIN else "bin")
    rscripts.mkdir()
    (rscripts / ("python.exe" if IS_WIN else "python")).write_bytes(b"")

    envs = find_conda_envs(root)
    assert [e.name for e in envs] == [root.name, "research"]
    assert all(e.kind == "conda" for e in envs)

    env = detect_env(tmp_path, environ={"CONDA_PREFIX": str(research)})
    assert env.kind == "conda" and env.name == "research"


def test_no_env_and_bad_start(tmp_path, clean_env):
    empty = tmp_path / "bare"
    empty.mkdir()
    assert detect_env(empty, environ=clean_env) is None
    with pytest.raises(VenvError, match="does not exist"):
        detect_env(tmp_path / "missing", environ=clean_env)


def test_activation_env_prepends_scripts(tmp_path, clean_env):
    _fake_venv(tmp_path / ".venv")
    env = detect_env(tmp_path, environ=clean_env)
    activated = activation_env(env, base_env={"PATH": "/usr/bin"})
    assert activated["VIRTUAL_ENV"] == str(tmp_path / ".venv")
    assert activated["PATH"].startswith(str(env.scripts_dir()))
    assert "/usr/bin" in activated["PATH"]
    assert "CONDA_PREFIX" not in activated


def test_python_version_with_real_interpreter(tmp_path, clean_env):
    # Point a fixture env at the running interpreter and ask its version.
    prefix = tmp_path / ".venv"
    scripts = prefix / ("Scripts" if IS_WIN else "bin")
    scripts.mkdir(parents=True)
    target = scripts / ("python.exe" if IS_WIN else "python")
    try:
        target.symlink_to(sys.executable)
    except OSError:
        target.write_bytes(Path(sys.executable).read_bytes())
    (prefix / "pyvenv.cfg").write_text("home = x\n", encoding="utf-8")
    env = detect_env(tmp_path, environ=clean_env)
    assert env is not None
    assert python_version(env) == \
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: .venv/venv/uv/conda detected with precedence; activation envs correct")
        print("WHISP-400 PASS: auto-detect project `.venv` / conda / uv Python environments")
    raise SystemExit(rc)
