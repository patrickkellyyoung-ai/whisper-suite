"""WHISP-418: hybrid `.wh` + Python package template (`whisper new --template hybrid`).

Generates a project where the Whisper entry program calls into a
real, importable Python package shipped beside it:

    myproj/
      whisper.toml            kind = "hybrid", entry = src/main.wh
      src/main.wh             pyimports the Python package
      myproj_pkg/__init__.py  re-exports the helpers
      myproj_pkg/helpers.py   plain Python helpers (greet/shout)
      pyproject.toml          minimal [project] metadata
      tests/test_main.wh      Whisper assert suite
      tests/test_helpers.py   pytest suite for the Python side
      README.md

Deterministic like the WHISP-102 scaffolder (identical name produces
byte-identical trees); existing non-empty destinations are refused
unless ``force=True`` (only scaffold-owned files overwritten).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from whisper_lang.cli.main import WhisperCLIError
from whisper_lang.cli.scaffold import ScaffoldReport, validate_name


@dataclass
class HybridReport(ScaffoldReport):
    package: str = ""

    def to_dict(self) -> dict:
        data = super().to_dict()
        data["package"] = self.package
        data["template"] = "hybrid"
        return data


def package_name(project_name: str) -> str:
    return project_name.replace("-", "_")


def hybrid_files(name: str) -> dict[str, str]:
    validate_name(name)
    pkg = package_name(name)
    toml = (
        "[package]\n"
        f'name = "{name}"\n'
        'version = "0.1.0"\n'
        'entry = "src/main.wh"\n'
        'kind = "hybrid"\n'
        "\n[hybrid]\n"
        f'python_package = "{pkg}"\n'
    )
    main_wh = (
        f'pyimport {pkg}\n'
        f'print("hello from {name} (hybrid)")\n'
        f'let greeting = {pkg}.greet("whisper")\n'
        "print(greeting)\n"
        "let answer = 40 + 2\n"
        "print(answer)\n"
    )
    helpers_py = (
        f'"""Helpers for the {name} hybrid project."""\n'
        "\n"
        "\n"
        "def greet(who: str) -> str:\n"
        '    """Return a greeting for ``who``."""\n'
        '    return f"hello, {who}"\n'
        "\n"
        "\n"
        "def shout(who: str) -> str:\n"
        '    """Return an uppercase greeting for ``who``."""\n'
        "    return greet(who).upper()\n"
    )
    init_py = (
        f'"""Python package for the {name} hybrid project."""\n'
        "\n"
        "from .helpers import greet, shout\n"
        "\n"
        '__all__ = ["greet", "shout"]\n'
    )
    pyproject = (
        "[build-system]\n"
        'requires = ["setuptools>=68"]\n'
        'build-backend = "setuptools.build_meta"\n'
        "\n[project]\n"
        f'name = "{name}"\n'
        'version = "0.1.0"\n'
        'description = "Hybrid Whisper + Python package"\n'
        'requires-python = ">=3.10"\n'
    )
    test_wh = 'assert 1 + 1 == 2\nprint("tests passed")\n'
    test_py = (
        f"from {pkg} import greet, shout\n"
        "\n"
        "\n"
        "def test_greet():\n"
        '    assert greet("whisper") == "hello, whisper"\n'
        "\n"
        "\n"
        "def test_shout():\n"
        '    assert shout("whisper") == "HELLO, WHISPER"\n'
    )
    readme = (
        f"# {name} (hybrid)\n\n"
        "A Whisper program with a Python package beside it, bridged by `pyimport`.\n\n"
        f"- Whisper entry: `src/main.wh` (imports the `{pkg}` package)\n"
        f"- Python helpers: `{pkg}/helpers.py`\n\n"
        "Run it with: `whisper run src/main.wh`\n"
        "Test the Whisper side with: `whisper test tests`\n"
        "Test the Python side with: `pytest tests/test_helpers.py`\n"
    )
    return {
        "whisper.toml": toml,
        "src/main.wh": main_wh,
        f"{pkg}/__init__.py": init_py,
        f"{pkg}/helpers.py": helpers_py,
        "pyproject.toml": pyproject,
        "tests/test_main.wh": test_wh,
        "tests/test_helpers.py": test_py,
        "README.md": readme,
    }


def scaffold_hybrid_project(name: str, parent: str | Path = ".", *,
                            force: bool = False) -> HybridReport:
    validate_name(name)
    root = Path(parent) / name
    if root.exists() and any(root.iterdir()) and not force:
        raise WhisperCLIError(
            f"destination {root} already exists and is not empty "
            "(pass force=True to overwrite scaffold files)")
    files = hybrid_files(name)
    created: list[str] = []
    for rel, content in sorted(files.items()):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        created.append(rel)
    return HybridReport(root=root, kind="hybrid", created=created,
                        package=package_name(name))


__all__ = ["HybridReport", "package_name", "hybrid_files",
           "scaffold_hybrid_project"]
