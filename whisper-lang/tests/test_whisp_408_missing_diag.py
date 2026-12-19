"""WHISP-408 acceptance: missing-package diagnostics with `Run:` remedy."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.py_missing_diag import (  # noqa: E402
    MissingPackageError, diagnose, format_diagnostic, import_or_diagnose,
    py_add_command, pypi_name, top_level,
)
from whisper_lang.runtime.pyimport import PyImportBridge  # noqa: E402

FAKE = "definitely_missing_whisp408_pkg"


def test_pypi_mapping_and_command():
    assert pypi_name("requests") == "requests"
    assert pypi_name("sklearn") == "scikit-learn"
    assert pypi_name("sklearn.linear_model") == "scikit-learn"
    assert pypi_name("PIL.Image") == "Pillow"
    assert py_add_command("requests") == "whisper pkg py-add requests"
    assert py_add_command("cv2") == "whisper pkg py-add opencv-python"
    assert top_level("a.b.c") == "a"
    with pytest.raises(ValueError):
        pypi_name("")


def test_format_diagnostic_actionable():
    text = format_diagnostic(FAKE)
    assert FAKE in text
    assert f"Run: whisper pkg py-add {FAKE}" in text
    mapped = format_diagnostic("sklearn")
    assert "scikit-learn" in mapped
    assert "Run: whisper pkg py-add scikit-learn" in mapped
    stdlib_text = format_diagnostic("json")
    assert "standard-library" in stdlib_text


def test_diagnose_present_and_missing():
    assert diagnose("json") is None
    assert diagnose("sys") is None
    err = diagnose(FAKE)
    assert isinstance(err, MissingPackageError)
    assert isinstance(err, ModuleNotFoundError)  # handler-compatible
    assert err.pypi_name == FAKE
    assert err.command == f"whisper pkg py-add {FAKE}"
    assert "Run: whisper pkg py-add" in str(err)
    near = diagnose("reqests")  # typo of a stdlib-adjacent name space
    assert near is not None  # still diagnosed (no crash on near-miss path)


def test_import_or_diagnose():
    mod = import_or_diagnose("json")
    assert mod.dumps({"a": 1}) == '{"a": 1}'
    with pytest.raises(MissingPackageError) as caught:
        import_or_diagnose(FAKE)
    assert caught.value.module_name == FAKE
    assert "Run: whisper pkg py-add" in str(caught.value)
    with pytest.raises(ModuleNotFoundError):  # still catchable the old way
        import_or_diagnose("PIL.no_such_submodule_whisp408")


def test_pyimport_bridge_integration():
    bridge = PyImportBridge()
    mod = bridge.pyimport("json", alias="js")
    assert bridge.modules["js"] is mod
    with pytest.raises(MissingPackageError) as caught:
        bridge.pyimport(FAKE)
    assert caught.value.command == f"whisper pkg py-add {FAKE}"
    assert "pyimport" in str(caught.value)
    with pytest.raises(ModuleNotFoundError):
        bridge.pyimport("no_such_pkg_whisp408_either")


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: missing imports produce Run: whisper pkg py-add remedy; bridge wired")
        print("WHISP-408 PASS: actionable missing-package diagnostics")
    raise SystemExit(rc)
