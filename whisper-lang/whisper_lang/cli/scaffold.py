"""WHISP-102: project scaffolder (`whisper new <name>`).

Generates ready-to-run Whisper projects:

* **console** — ``whisper.toml`` (kind=console), ``src/main.wh`` entry
  program, ``tests/test_main.wh`` assert suite, ``README.md``.
* **library** — ``whisper.toml`` (kind=library), ``src/lib.wh``,
  ``tests/test_lib.wh``, ``README.md``.

Names must be valid package names (``[a-z][a-z0-9_-]*``). Existing
non-empty destinations are refused unless ``force=True``, in which case
only scaffold-owned files are overwritten. Generation is deterministic:
identical name+kind produce byte-identical trees.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from whisper_lang.cli.main import WhisperCLIError

_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]*$")


@dataclass
class ScaffoldReport:
    root: Path
    kind: str
    created: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"root": str(self.root), "kind": self.kind, "created": self.created}


def validate_name(name: str) -> str:
    if not _NAME_RE.match(name or ""):
        raise WhisperCLIError(
            f"invalid project name {name!r}: use lowercase letters, digits, '-' or '_' "
            "starting with a letter")
    return name


def _templates(name: str, kind: str) -> dict[str, str]:
    if kind == "console":
        entry = "src/main.wh"
        main_src = (
            f'print("hello from {name}")\n'
            "let answer = 40 + 2\n"
            "print(answer)\n"
        )
        test_src = 'assert 1 + 1 == 2\nprint("tests passed")\n'
    elif kind == "library":
        entry = "src/lib.wh"
        main_src = (
            f'let greeting = "hello from {name}"\n'
            "print(greeting)\n"
        )
        test_src = 'assert "hello" == "hello"\nprint("tests passed")\n'
    else:
        raise WhisperCLIError(f"unknown project kind {kind!r}; expected 'console' or 'library'")
    toml = (
        "[package]\n"
        f'name = "{name}"\n'
        'version = "0.1.0"\n'
        f'entry = "{entry}"\n'
        f'kind = "{kind}"\n'
    )
    readme = (
        f"# {name}\n\n"
        f"A Whisper {kind} project.\n\n"
        "Run it with: `whisper run " + entry + "`\n"
        "Test it with: `whisper test tests`\n"
    )
    test_name = "test_main.wh" if kind == "console" else "test_lib.wh"
    return {
        "whisper.toml": toml,
        entry: main_src,
        f"tests/{test_name}": test_src,
        "README.md": readme,
    }


def scaffold_project(name: str, parent: str | Path = ".", *, kind: str = "console",
                     force: bool = False) -> ScaffoldReport:
    validate_name(name)
    if kind not in ("console", "library"):
        raise WhisperCLIError(f"unknown project kind {kind!r}; expected 'console' or 'library'")
    root = Path(parent) / name
    if root.exists() and any(root.iterdir()) and not force:
        raise WhisperCLIError(f"destination {root} already exists and is not empty "
                              "(pass force=True to overwrite scaffold files)")
    files = _templates(name, kind)
    created: list[str] = []
    for rel, content in sorted(files.items()):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        created.append(rel)
    return ScaffoldReport(root=root, kind=kind, created=created)
