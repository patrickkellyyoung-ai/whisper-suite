"""WHISP-418 acceptance: hybrid template tree, Python package works, CLI wired."""
import importlib
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.cli.main import WhisperCLIError, main as cli_main  # noqa: E402
from whisper_lang.cli.template_hybrid import (  # noqa: E402
    hybrid_files, package_name, scaffold_hybrid_project,
)

EXPECTED = {
    "whisper.toml", "src/main.wh", "myproj/__init__.py", "myproj/helpers.py",
    "pyproject.toml", "tests/test_main.wh", "tests/test_helpers.py", "README.md",
}


def test_tree_and_manifests(tmp_path):
    report = scaffold_hybrid_project("myproj", tmp_path)
    assert report.kind == "hybrid" and report.package == "myproj"
    assert set(report.created) == EXPECTED
    manifest = tomllib.loads((tmp_path / "myproj" / "whisper.toml").read_text())
    assert manifest["package"]["kind"] == "hybrid"
    assert manifest["package"]["entry"] == "src/main.wh"
    assert manifest["hybrid"]["python_package"] == "myproj"
    pyproject = tomllib.loads((tmp_path / "myproj" / "pyproject.toml").read_text())
    assert pyproject["project"]["name"] == "myproj"
    main_wh = (tmp_path / "myproj" / "src" / "main.wh").read_text()
    assert "pyimport myproj" in main_wh


def test_generated_python_package_actually_imports(tmp_path, monkeypatch):
    scaffold_hybrid_project("myproj", tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path / "myproj"))
    sys.modules.pop("myproj", None)
    pkg = importlib.import_module("myproj")
    assert pkg.greet("whisper") == "hello, whisper"
    assert pkg.shout("whisper") == "HELLO, WHISPER"
    sys.modules.pop("myproj", None)
    sys.modules.pop("myproj.helpers", None)


def test_hyphenated_name_package_mapping(tmp_path):
    assert package_name("my-cool-proj") == "my_cool_proj"
    report = scaffold_hybrid_project("my-cool-proj", tmp_path)
    assert "my_cool_proj/helpers.py" in report.created
    main_wh = (tmp_path / "my-cool-proj" / "src" / "main.wh").read_text()
    assert "pyimport my_cool_proj" in main_wh


def test_deterministic_and_refuses_existing(tmp_path):
    first = scaffold_hybrid_project("detproj", tmp_path)
    snapshot = {rel: (first.root / rel).read_bytes() for rel in first.created}
    with pytest.raises(WhisperCLIError, match="already exists"):
        scaffold_hybrid_project("detproj", tmp_path)
    scaffold_hybrid_project("detproj", tmp_path, force=True)
    again = {rel: (first.root / rel).read_bytes() for rel in first.created}
    assert again == snapshot  # byte-identical regeneration
    with pytest.raises(WhisperCLIError, match="invalid project name"):
        scaffold_hybrid_project("Bad Name", tmp_path)


def test_cli_new_template_hybrid(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli_main(["new", "cliproj", "--template", "hybrid"]) == 0
    out = capsys.readouterr().out
    assert "created hybrid project" in out
    assert (tmp_path / "cliproj" / "cliproj" / "helpers.py").is_file()
    assert (tmp_path / "cliproj" / "src" / "main.wh").is_file()
    # Existing kinds still work through the same command.
    assert cli_main(["new", "plainproj"]) == 0
    assert (tmp_path / "plainproj" / "src" / "main.wh").is_file()
    capsys.readouterr()


def test_hybrid_files_pure(tmp_path):
    files = hybrid_files("myproj")
    assert set(files) == EXPECTED
    assert all(isinstance(v, str) and v for v in files.values())


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: hybrid tree generated, Python package imports, CLI --template hybrid wired")
        print("WHISP-418 PASS: hybrid `.wh` + Python package template (`whisper new --template hybrid`)")
    raise SystemExit(rc)
