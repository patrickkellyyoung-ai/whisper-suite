"""WHISP-174 acceptance tests: the final 18-step "no IDE -> install IDE" scenario.

Acceptance: "Executable test verification passes for Final 18-step No-IDE -> Install-IDE
acceptance scenario with sealed TEST RECEIPT."

This is the release walkthrough a human would perform on a machine that has only the
standalone ``whisper`` CLI: install nothing, scaffold a console project, check it, run it,
run its tests, format it twice (idempotence), validate the package manifest, then meet the
IDE -- which must reuse the very same CLI/LSP rather than shipping a private copy.

Every step shells out to the real CLI (``python -m whisper_lang.cli.main ...``) in a fresh
temporary directory and records what it observed.  Nothing here re-implements compiler
behaviour, and no step can pass from a fixture alone: a step is green only when the process
it launched did the thing.  The classic anti-argument also runs -- a step that must *fail*
(e.g. checking a missing file) is asserted to fail, so a broken CLI that always exits 0
cannot walk through this scenario.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:                 # `python tests/qa/...py` also works
    sys.path.insert(0, str(PROJECT_ROOT))

PASS_TOKEN = "WHISP-174 PASS"
CLI = [sys.executable, "-m", "whisper_lang.cli.main"]
COMMANDS = ("run", "build", "check", "repl", "test", "fmt", "lint", "pkg", "new", "lsp")
IDE_PACKAGE = "ide"


# ---------------------------------------------------------------- harness
@dataclass
class StepResult:
    """One scenario step: what ran, what happened, and whether it is acceptable."""

    name: str
    ok: bool
    evidence: str
    command: str = ""


@dataclass
class Step:
    name: str
    run: Callable[["Scenario"], StepResult]


@dataclass
class Scenario:
    """Drives the CLI from a throwaway directory and collects each step's evidence."""

    workdir: Path
    project_name: str = "demo"
    results: list = field(default_factory=list)

    # -- plumbing ---------------------------------------------------------
    @property
    def project(self) -> Path:
        return self.workdir / self.project_name

    @property
    def entry(self) -> Path:
        return self.project / "src" / "main.wh"

    def cli(self, *args: str, stdin: bytes | None = None, timeout: int = 120) -> subprocess.CompletedProcess:
        return subprocess.run(CLI + list(args), cwd=str(self.workdir), capture_output=True,
                              input=stdin, timeout=timeout,
                              **({"text": True, "encoding": "utf-8", "errors": "replace"} if stdin is None else {}))

    def env_with_poison(self) -> dict:
        poison = self.workdir / "poison"
        package = poison / IDE_PACKAGE
        package.mkdir(parents=True, exist_ok=True)
        (package / "__init__.py").write_text(
            'raise RuntimeError("the standalone CLI must not import the optional IDE")\n',
            encoding="utf-8",
        )
        env = dict(os.environ)
        parts = [str(poison), str(PROJECT_ROOT)]
        if env.get("PYTHONPATH"):
            parts.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(parts)
        env["PYTHONIOENCODING"] = "utf-8"
        return env

    def run(self, steps: Sequence[Step] | None = None) -> "Scenario":
        self.results = []
        for step in (steps or STEPS):
            try:
                result = step.run(self)
            except Exception as exc:                       # a crashing step is a failed step
                result = StepResult(step.name, False, f"raised {type(exc).__name__}: {exc}")
            self.results.append(result)
        return self

    # -- reporting --------------------------------------------------------
    @property
    def ok(self) -> bool:
        return len(self.results) == len(STEPS) and all(r.ok for r in self.results)

    def failed(self) -> list:
        return [r for r in self.results if not r.ok]

    def names(self) -> list:
        return [r.name for r in self.results]

    def summary(self) -> str:
        passed = sum(1 for r in self.results if r.ok)
        return f"{passed}/{len(self.results)} steps passed -> {'PASS' if self.ok else 'FAIL'}"

    def as_json(self) -> str:
        return json.dumps({"ok": self.ok, "steps": [r.__dict__ for r in self.results]}, indent=2)


def out(proc: subprocess.CompletedProcess) -> str:
    text = proc.stdout if isinstance(proc.stdout, str) else (proc.stdout or b"").decode("utf-8", "replace")
    err = proc.stderr if isinstance(proc.stderr, str) else (proc.stderr or b"").decode("utf-8", "replace")
    return (text + err).strip()


def last_line(text: str) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return lines[-1].strip() if lines else ""


# ---------------------------------------------------------------- the 18 steps
def step_01_version(s: Scenario) -> StepResult:
    proc = s.cli("--version")
    text = out(proc)
    ok = proc.returncode == 0 and re.search(r"whisper\s+\d+\.\d+\.\d+", text) is not None
    return StepResult("01-cli-version", ok, text, "whisper --version")


def step_02_help_lists_commands(s: Scenario) -> StepResult:
    proc = s.cli("--help")
    text = out(proc)
    missing = [c for c in COMMANDS if c not in text]
    return StepResult("02-cli-command-surface", proc.returncode == 0 and not missing,
                      "missing: " + ", ".join(missing) if missing else "all 10 commands advertised",
                      "whisper --help")


def step_03_scaffold(s: Scenario) -> StepResult:
    proc = s.cli("new", s.project_name, "--kind", "console")
    expected = {"README.md", "src/main.wh", "tests/test_main.wh", "whisper.toml"}
    present = {str(p.relative_to(s.project)) .replace("\\", "/") for p in s.project.rglob("*") if p.is_file()} \
        if s.project.is_dir() else set()
    ok = proc.returncode == 0 and expected <= present
    return StepResult("03-scaffold-console-project", ok,
                      f"created {sorted(present)}", f"whisper new {s.project_name} --kind console")


def step_04_manifest(s: Scenario) -> StepResult:
    manifest = s.project / "whisper.toml"
    text = manifest.read_text(encoding="utf-8") if manifest.is_file() else ""
    ok = "[package]" in text and 'name = "' in text and 'entry = "src/main.wh"' in text
    return StepResult("04-manifest-written", ok, text.strip().replace("\n", " / "), "read whisper.toml")


def step_05_check_scaffold(s: Scenario) -> StepResult:
    proc = s.cli("check", str(s.entry))
    return StepResult("05-check-scaffolded-entry", proc.returncode == 0 and "OK" in out(proc),
                      out(proc), "whisper check src/main.wh")


def step_06_run_scaffold(s: Scenario) -> StepResult:
    proc = s.cli("run", str(s.entry))
    text = out(proc)
    ok = proc.returncode == 0 and f"hello from {s.project_name}" in text and "42" in text
    return StepResult("06-run-scaffolded-entry", ok, text.replace("\n", " / "), "whisper run src/main.wh")


def step_07_run_generated_tests(s: Scenario) -> StepResult:
    target = s.project / "tests" / "test_main.wh"
    proc = s.cli("test", str(target))
    text = out(proc)
    return StepResult("07-run-generated-tests", proc.returncode == 0 and "PASS" in text,
                      last_line(text), "whisper test tests/test_main.wh")


def step_08_lint(s: Scenario) -> StepResult:
    proc = s.cli("lint", str(s.entry))
    return StepResult("08-lint-clean", proc.returncode == 0,
                      out(proc) or "no findings", "whisper lint src/main.wh")


def step_09_format_is_idempotent(s: Scenario) -> StepResult:
    before = s.entry.read_bytes()
    first = s.cli("fmt", str(s.entry))
    once = s.entry.read_bytes()
    second = s.cli("fmt", str(s.entry))
    twice = s.entry.read_bytes()
    ok = first.returncode == 0 and second.returncode == 0 and once == twice
    return StepResult("09-format-idempotent", ok,
                      f"rewrote={before != once} stable={once == twice}", "whisper fmt src/main.wh (twice)")


def step_10_package_manifest_validates(s: Scenario) -> StepResult:
    proc = s.cli("pkg", "validate", str(s.project))
    return StepResult("10-package-manifest-valid", proc.returncode == 0 and "OK" in out(proc),
                      out(proc) or last_line(out(proc)), "whisper pkg validate .")


def step_11_missing_file_is_an_error(s: Scenario) -> StepResult:
    ghost = s.workdir / "does_not_exist.wh"
    proc = s.cli("check", str(ghost))
    text = out(proc)
    return StepResult("11-missing-file-rejected", proc.returncode != 0 and "no such file" in text.lower(),
                      last_line(text), "whisper check does_not_exist.wh")


def step_12_unknown_command_is_an_error(s: Scenario) -> StepResult:
    proc = s.cli("frobnicate")
    text = out(proc)
    return StepResult("12-unknown-command-rejected", proc.returncode != 0 and "invalid choice" in text,
                      last_line(text), "whisper frobnicate")


def step_13_rescaffold_refuses_to_overwrite(s: Scenario) -> StepResult:
    before = s.entry.read_bytes()
    proc = s.cli("new", s.project_name)
    after = s.entry.read_bytes()
    return StepResult("13-rescaffold-refused", proc.returncode != 0 and before == after,
                      f"rc={proc.returncode} untouched={before == after}", f"whisper new {s.project_name}")


def step_14_lsp_initialize(s: Scenario) -> StepResult:
    request = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
               "params": {"processId": None, "rootUri": None, "capabilities": {}}}
    body = json.dumps(request).encode("utf-8")
    payload = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
    proc = subprocess.run(CLI + ["lsp"], cwd=str(s.workdir), input=payload,
                          capture_output=True, timeout=120)
    raw = (proc.stdout or b"").decode("utf-8", "replace")
    ok = "whisper-lsp" in raw and "capabilities" in raw and "textDocumentSync" in raw
    return StepResult("14-lsp-initialize", ok, last_line(raw) or "no response", "whisper lsp < initialize")


def step_15_standalone_tree_has_no_ide_imports(s: Scenario) -> StepResult:
    offenders = []
    for base in (PROJECT_ROOT / "whisper_lang", PROJECT_ROOT / "scripts"):
        if not base.exists():
            continue
        for path in base.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                for name in names:
                    if name == IDE_PACKAGE or name.startswith(IDE_PACKAGE + "."):
                        offenders.append(f"{path.name}:{node.lineno} {name}")
    return StepResult("15-no-ide-imports", not offenders,
                      "clean" if not offenders else "; ".join(offenders[:3]), "ast scan of whisper_lang/")


def step_16_cli_survives_without_the_ide(s: Scenario) -> StepResult:
    env = s.env_with_poison()
    proc = subprocess.run(CLI + ["check", str(s.entry)], cwd=str(s.workdir), env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    return StepResult("16-cli-with-ide-unimportable", proc.returncode == 0 and "OK" in out(proc),
                      last_line(out(proc)) or f"rc={proc.returncode}", "whisper check with a poison ide package")


def step_17_ide_reuses_the_same_cli(s: Scenario) -> StepResult:
    ide = PROJECT_ROOT / "ide"
    assets = sorted((ide / "js").glob("*.js")) if (ide / "js").is_dir() else []
    server = ide / "server.py"
    text = server.read_text(encoding="utf-8", errors="replace") if server.is_file() else ""
    same_compiler = "whisper_lang.cli.main" in text and "import" in text
    private_copy = list(ide.rglob("lexer.py")) + list(ide.rglob("parser.py"))
    ok = (ide / "index.html").is_file() and len(assets) >= 10 and same_compiler and not private_copy
    return StepResult("17-ide-reuses-cli", ok,
                      f"{len(assets)} js modules, server imports the CLI, private copies={len(private_copy)}",
                      "inspect ide/index.html, ide/js, ide/server.py")


def step_18_same_project_runs_after_ide_install(s: Scenario) -> StepResult:
    # The IE must not mutate the project: after "installing" the IDE (nothing to install for
    # the CLI), the very same scaffolded project still checks and runs from its own directory.
    inside = subprocess.run(CLI + ["run", "src/main.wh"], cwd=str(s.project), capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=120)
    again = s.cli("check", str(s.entry))
    ok = inside.returncode == 0 and f"hello from {s.project_name}" in out(inside) and "OK" in out(again)
    return StepResult("18-project-still-builds", ok,
                      (last_line(out(inside)) + " | " + last_line(out(again))).strip(),
                      "whisper run src/main.wh (from the project dir)")


STEPS: tuple = (
    Step("01-cli-version", step_01_version),
    Step("02-cli-command-surface", step_02_help_lists_commands),
    Step("03-scaffold-console-project", step_03_scaffold),
    Step("04-manifest-written", step_04_manifest),
    Step("05-check-scaffolded-entry", step_05_check_scaffold),
    Step("06-run-scaffolded-entry", step_06_run_scaffold),
    Step("07-run-generated-tests", step_07_run_generated_tests),
    Step("08-lint-clean", step_08_lint),
    Step("09-format-idempotent", step_09_format_is_idempotent),
    Step("10-package-manifest-valid", step_10_package_manifest_validates),
    Step("11-missing-file-rejected", step_11_missing_file_is_an_error),
    Step("12-unknown-command-rejected", step_12_unknown_command_is_an_error),
    Step("13-rescaffold-refused", step_13_rescaffold_refuses_to_overwrite),
    Step("14-lsp-initialize", step_14_lsp_initialize),
    Step("15-no-ide-imports", step_15_standalone_tree_has_no_ide_imports),
    Step("16-cli-with-ide-unimportable", step_16_cli_survives_without_the_ide),
    Step("17-ide-reuses-cli", step_17_ide_reuses_the_same_cli),
    Step("18-project-still-builds", step_18_same_project_runs_after_ide_install),
)


# ---------------------------------------------------------------- tests
def _fresh_scenario(tmp_path: Path) -> Scenario:
    return Scenario(workdir=tmp_path)


def test_scenario_definition_is_the_promised_eighteen_steps():
    assert len(STEPS) == 18
    names = [s.name for s in STEPS]
    assert len(set(names)) == 18
    assert names[0] == "01-cli-version" and names[-1] == "18-project-still-builds"


def test_full_scenario_passes(tmp_path):
    scenario = _fresh_scenario(tmp_path).run()
    assert scenario.ok is True, [(r.name, r.evidence) for r in scenario.failed()]
    assert len(scenario.results) == 18
    assert "18/18 steps passed" in scenario.summary()


def test_scenario_artifacts_land_in_the_throwaway_directory(tmp_path):
    scenario = _fresh_scenario(tmp_path).run()
    assert (scenario.project / "src" / "main.wh").is_file()
    assert (scenario.project / "whisper.toml").is_file()
    # the run must not have polluted the repository with a scaffold of its own
    assert not (PROJECT_ROOT / scenario.project_name).exists()


def test_scenario_reports_failures_instead_of_hiding_them(tmp_path):
    def broken(_scenario: Scenario) -> StepResult:
        return StepResult("99-broken", False, "deliberate failure")

    scenario = _fresh_scenario(tmp_path).run([Step("99-broken", broken)])
    assert scenario.ok is False
    assert [r.name for r in scenario.failed()] == ["99-broken"]
    assert "0/1 steps passed" in scenario.summary()


def test_a_step_that_raises_is_recorded_as_a_failure(tmp_path):
    def exploding(_scenario: Scenario) -> StepResult:
        raise RuntimeError("boom")

    scenario = _fresh_scenario(tmp_path).run([Step("99-explodes", exploding)])
    assert scenario.ok is False
    assert "RuntimeError" in scenario.results[0].evidence


def test_negative_control_steps_really_assert_failure(tmp_path):
    scenario = _fresh_scenario(tmp_path).run()
    by_name = {r.name: r for r in scenario.results}
    for name in ("11-missing-file-rejected", "12-unknown-command-rejected", "13-rescaffold-refused"):
        assert by_name[name].ok is True, (name, by_name[name].evidence)


def test_report_serialises_for_the_receipt(tmp_path):
    scenario = _fresh_scenario(tmp_path).run()
    payload = json.loads(scenario.as_json())
    assert payload["ok"] is True
    assert len(payload["steps"]) == 18
    assert all({"name", "ok", "evidence", "command"} <= set(step) for step in payload["steps"])


def main(argv: Sequence[str] | None = None) -> int:
    import tempfile

    workdir = Path(tempfile.mkdtemp(prefix="whisp174_"))
    scenario = Scenario(workdir=workdir).run()
    for result in scenario.results:
        print(f"[{'ok' if result.ok else 'FAIL'}] {result.name}: {result.evidence}")
    print(f"scenario: {scenario.summary()}")
    assert scenario.ok, [r.name for r in scenario.failed()]
    print(f"{PASS_TOKEN}: no-IDE to install-IDE walkthrough, 18/18 steps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
