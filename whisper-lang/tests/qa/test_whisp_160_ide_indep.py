"""WHISP-160 acceptance tests: IDE-independence audit.

Acceptance: "Executable test verification passes for IDE-Independence Audit (full CLI
passes with ide/ removed) with sealed TEST RECEIPT."

The claim under audit is the wave's central rule: the optional IDE invokes the exact same
standalone CLI/compiler and owns no private compiler copy, so **removing the whole ``ide/``
tree must not change anything about the command line**.  This file proves that the hard
way instead of by inspection:

1. *Static*: parse every module under ``whisper_lang/`` and ``scripts/`` and refuse any
   ``import ide`` / ``from ide import ...`` outside the IDE tree itself.
2. *Dynamic*: build a poison ``ide`` package that raises on import, put it first on
   ``PYTHONPATH``, and run the real CLI (help, version, check, lint, fmt) inside that
   environment.  If any CLI path quietly depends on the IDE, the commands blow up.
3. *Control*: prove the poison actually bites, so a green run cannot be vacuous.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:                 # `python tests/qa/...py` also works
    sys.path.insert(0, str(PROJECT_ROOT))

PASS_TOKEN = "WHISP-160 PASS"
CLI = [sys.executable, "-m", "whisper_lang.cli.main"]
IDE_PACKAGE = "ide"
SOURCE_ROOTS = ("whisper_lang", "scripts")

#: a valid subset program the standalone checker accepts
PROGRAM = """fn main():
    let x = 1
    return x
"""


@dataclass
class Check:
    """One audited claim, with the evidence that decided it."""

    name: str
    ok: bool
    detail: str = ""
    command: str = ""


@dataclass
class AuditReport:
    checks: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(c.ok for c in self.checks)

    def failed(self) -> list:
        return [c for c in self.checks if not c.ok]

    def names(self) -> list:
        return [c.name for c in self.checks]

    def summary(self) -> str:
        return (f"{len(self.checks)} checks, {len(self.failed())} failed -> "
                f"{'PASS' if self.ok else 'FAIL'}")

    def as_json(self) -> str:
        return json.dumps({"ok": self.ok, "checks": [c.__dict__ for c in self.checks]}, indent=2)


# ---------------------------------------------------------------- static audit
def iter_source_files(root: Path) -> Iterable[Path]:
    for part in SOURCE_ROOTS:
        base = root / part
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            yield path


def ide_imports(path: Path) -> list:
    """Every ``import ide`` / ``from ide.x import y`` in one file, as ``(line, statement)``."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))
    except SyntaxError:
        return []
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == IDE_PACKAGE or alias.name.startswith(IDE_PACKAGE + "."):
                    found.append((node.lineno, f"import {alias.name}"))
        elif isinstance(node, ast.ImportFrom) and node.module and (
                node.module == IDE_PACKAGE or node.module.startswith(IDE_PACKAGE + ".")):
            found.append((node.lineno, f"from {node.module} import ..."))
    return found


def static_offenders(root: Path) -> list:
    """Files that reach from the standalone tree into the optional IDE."""
    offenders = []
    for path in iter_source_files(root):
        for line, statement in ide_imports(path):
            offenders.append({"path": str(path), "line": line, "statement": statement})
    return offenders


# ---------------------------------------------------------------- dynamic audit
def write_poison(tmp: Path) -> Path:
    """An ``ide`` package that refuses to be imported, shadowing the real one."""
    poison = tmp / "poison"
    package = poison / IDE_PACKAGE
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text(
        'raise RuntimeError("the standalone CLI must not import the optional IDE")\n',
        encoding="utf-8",
    )
    return poison


def cli_env(poison: Path) -> dict:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([str(poison), str(PROJECT_ROOT)]
                                        + ([existing] if existing else []))
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_cli(args: Sequence[str], cwd: Path, env: dict, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(CLI + list(args), cwd=str(cwd), env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=timeout)


def combined(proc: subprocess.CompletedProcess) -> str:
    return ((proc.stdout or "") + (proc.stderr or "")).strip()


# ---------------------------------------------------------------- the audit
def audit(root: Path = PROJECT_ROOT, workdir: Path | None = None, tmp: Path | None = None) -> AuditReport:
    """Run every independence check and return the collected evidence."""
    import tempfile

    report = AuditReport()
    offenders = static_offenders(root)
    report.checks.append(Check(
        "no-ide-imports", not offenders,
        "clean" if not offenders else f"{len(offenders)} import(s) of the IDE: {offenders[:3]}",
        "ast scan of whisper_lang/ and scripts/"))

    tmp = Path(tmp or tempfile.mkdtemp(prefix="whisp160_"))
    poison = write_poison(tmp)
    env = cli_env(poison)

    control = subprocess.run([sys.executable, "-c", "import ide"], cwd=str(tmp), env=env,
                             capture_output=True, text=True, timeout=120)
    report.checks.append(Check(
        "poison-is-live", control.returncode != 0 and "must not import" in combined(control),
        f"rc={control.returncode}",
        f"{Path(sys.executable).name} -c 'import ide'"))

    cwd = Path(workdir or tmp)
    help_proc = run_cli(["--help"], cwd, env)
    report.checks.append(Check(
        "cli-help", help_proc.returncode == 0 and "usage: whisper" in combined(help_proc),
        f"rc={help_proc.returncode}", "whisper --help"))

    version_proc = run_cli(["--version"], cwd, env)
    report.checks.append(Check(
        "cli-version", version_proc.returncode == 0 and combined(version_proc) != "",
        combined(version_proc).splitlines()[-1] if combined(version_proc) else "no output",
        "whisper --version"))

    program = cwd / "independence_probe.wh"
    program.write_text(PROGRAM, encoding="utf-8")
    check_proc = run_cli(["check", str(program)], cwd, env)
    report.checks.append(Check(
        "cli-check", check_proc.returncode == 0,
        combined(check_proc).splitlines()[-1] if combined(check_proc) else "no output",
        "whisper check independence_probe.wh"))

    lint_proc = run_cli(["lint", str(program)], cwd, env)
    report.checks.append(Check(
        "cli-lint", lint_proc.returncode == 0,
        combined(lint_proc).splitlines()[-1] if combined(lint_proc) else "no output",
        "whisper lint independence_probe.wh"))

    fmt_proc = run_cli(["fmt", str(program)], cwd, env)
    report.checks.append(Check(
        "cli-fmt", fmt_proc.returncode == 0,
        combined(fmt_proc).splitlines()[-1] if combined(fmt_proc) else "no output",
        "whisper fmt independence_probe.wh"))

    tree_proc = run_cli(["new", "--help"], cwd, env)
    report.checks.append(Check(
        "cli-new-help", tree_proc.returncode == 0,
        f"rc={tree_proc.returncode}", "whisper new --help"))
    return report


# ---------------------------------------------------------------- tests
def test_static_audit_finds_no_ide_imports_in_standalone_tree():
    offenders = static_offenders(PROJECT_ROOT)
    assert offenders == [], offenders[:5]
    # the scan must actually be looking at files, or "clean" means nothing
    assert sum(1 for _ in iter_source_files(PROJECT_ROOT)) >= 10


def test_scan_would_catch_a_real_offender(tmp_path):
    pkg = tmp_path / "whisper_lang"
    pkg.mkdir()
    (pkg / "leaky.py").write_text("import ide\nfrom ide.server import serve\n", encoding="utf-8")
    (pkg / "clean.py").write_text("import json\nfrom whisper_lang import version_policy\n",
                                  encoding="utf-8")
    offenders = static_offenders(tmp_path)
    assert {o["statement"] for o in offenders} == {"import ide", "from ide.server import ..."}
    assert {Path(o["path"]).name for o in offenders} == {"leaky.py"}
    assert {o["line"] for o in offenders} == {1, 2}


def test_poison_package_actually_blocks_the_import(tmp_path):
    poison = write_poison(tmp_path)
    proc = subprocess.run([sys.executable, "-c", "import ide"], cwd=str(tmp_path),
                          env=cli_env(poison), capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0
    assert "must not import" in combined(proc)


def test_cli_runs_with_the_ide_made_unimportable(tmp_path):
    report = audit(PROJECT_ROOT, workdir=tmp_path, tmp=tmp_path / "work")
    assert report.ok is True, report.failed()
    assert report.names() == [
        "no-ide-imports", "poison-is-live", "cli-help", "cli-version",
        "cli-check", "cli-lint", "cli-fmt", "cli-new-help",
    ]


def test_report_is_serialisable_and_explains_itself(tmp_path):
    report = audit(PROJECT_ROOT, workdir=tmp_path, tmp=tmp_path / "work")
    payload = json.loads(report.as_json())
    assert payload["ok"] is True
    assert len(payload["checks"]) == 8
    assert all({"name", "ok", "detail", "command"} <= set(c) for c in payload["checks"])
    assert "8 checks, 0 failed" in report.summary()


def test_failed_check_makes_the_audit_fail():
    report = AuditReport([Check("good", True, "fine"), Check("bad", False, "nope")])
    assert report.ok is False
    assert [c.name for c in report.failed()] == ["bad"]
    assert AuditReport().ok is False        # an empty audit is not a pass


def test_ide_tree_is_optional_not_required():
    # The IDE may exist, but nothing in the standalone tree may need it: the static scan
    # above is the proof.  Here we only pin that the audit does not assume ide/ exists.
    assert not (PROJECT_ROOT / "whisper_lang" / IDE_PACKAGE).exists()
    assert (PROJECT_ROOT / "whisper_lang").is_dir()


def main(argv: Sequence[str] | None = None) -> int:
    report = audit()
    for check in report.checks:
        print(f"[{'ok' if check.ok else 'FAIL'}] {check.name}: {check.detail}")
    print(f"ide-independence audit: {report.summary()}")
    assert report.ok, [c.name for c in report.failed()]
    print(f"{PASS_TOKEN}: standalone CLI verified with the optional IDE made unimportable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
