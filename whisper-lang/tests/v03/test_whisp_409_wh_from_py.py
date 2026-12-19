"""WHISP-409 Python import integration for executable Whisper modules."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.wh_from_py import WhisperImportError, install, installed, uninstall


def test_python_import_exports_whisper_functions_values_and_structs():
    workspace = ROOT / "tests" / "v03" / "_whisp409_import"
    workspace.mkdir(parents=True, exist_ok=True)
    module_file = workspace / "whisp409_fixture.wh"
    module_file.write_text('''fn add(a: i64, b: i64) -> i64:
    return a + b

let answer = add(20, 22)

struct Point:
    x: i64
    y: i64
''', encoding="utf-8")
    name = "whisp409_fixture"
    sys.path.insert(0, str(workspace))
    try:
        finder = install()
        assert install() is finder, "install must be idempotent"
        importlib.invalidate_caches()
        module = importlib.import_module(name)
        assert module.add(19, 23) == 42
        assert module.answer == 42
        assert module.Point(x=3, y=4).to_dict() == {"x": 3, "y": 4}
        assert Path(module.__file__) == module_file.resolve()
        assert importlib.reload(module).answer == 42
    finally:
        sys.modules.pop(name, None)
        uninstall()
        sys.path.remove(str(workspace))
        module_file.unlink(missing_ok=True)
        workspace.rmdir()


def test_context_manager_restores_hook_and_failed_import_is_actionable():
    workspace = ROOT / "tests" / "v03" / "_whisp409_import"
    workspace.mkdir(parents=True, exist_ok=True)
    broken = workspace / "whisp409_broken.wh"
    broken.write_text("fn broken(:\n", encoding="utf-8")
    name = "whisp409_broken"
    sys.path.insert(0, str(workspace))
    try:
        with installed():
            importlib.invalidate_caches()
            with pytest.raises(WhisperImportError, match="cannot import Whisper module"):
                importlib.import_module(name)
        assert not any(type(f).__name__ == "WhisperFinder" for f in sys.meta_path)
        assert name not in sys.modules
    finally:
        sys.modules.pop(name, None)
        sys.path.remove(str(workspace))
        broken.unlink(missing_ok=True)
        workspace.rmdir()


def test_normal_python_module_takes_precedence_over_whisper_source():
    workspace = ROOT / "tests" / "v03" / "_whisp409_import"
    workspace.mkdir(parents=True, exist_ok=True)
    name = "whisp409_conflict"
    py_file = workspace / f"{name}.py"
    wh_file = workspace / f"{name}.wh"
    py_file.write_text("value = 'python'\n", encoding="utf-8")
    wh_file.write_text('let value = "whisper"\n', encoding="utf-8")
    sys.path.insert(0, str(workspace))
    old_dont_write = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        with installed():
            importlib.invalidate_caches()
            module = importlib.import_module(name)
            assert module.value == "python"
    finally:
        sys.modules.pop(name, None)
        sys.dont_write_bytecode = old_dont_write
        sys.path.remove(str(workspace))
        py_file.unlink(missing_ok=True)
        wh_file.unlink(missing_ok=True)
        workspace.rmdir()


def main() -> int:
    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if rc == pytest.ExitCode.OK:
        print("WHISP409_PY_IMPORT_PASS")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
