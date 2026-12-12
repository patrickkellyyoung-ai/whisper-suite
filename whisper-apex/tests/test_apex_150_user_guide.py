"""APEX-150: Installation, workflow & security documentation tests.

The guide is only useful if it is true. These tests check it against the
repository it describes: every repo path it names must exist, every
``python -m apex...`` command must map to a real module, the documented default
ports must match the adapters, the security claims must point at real modules,
and one documented command is actually executed.

Run: python tests/test_apex_150_user_guide.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "USER_GUIDE.md"

PATH_TOKEN = re.compile(r"\b((?:apex|ui|tests|docs|scripts)/[A-Za-z0-9_./-]+\.(?:py|js|html|md|json))\b")
MODULE_CMD = re.compile(r"python -m (apex(?:\.[A-Za-z0-9_]+)+)\b")
PORT_CLAIM = re.compile(r"\b(11434|8080)\b")


def guide_text() -> str:
    assert GUIDE.is_file(), f"missing {GUIDE}"
    return GUIDE.read_text(encoding="utf-8")


def test_required_sections_present():
    text = guide_text()
    for heading in [
        "# Whisper APEX — User Guide",
        "## 1. What APEX is",
        "## 2. Requirements and installation",
        "## 3. Choosing a model provider",
        "## 4. Everyday workflow",
        "## 5. Security model",
        "## 6. Troubleshooting",
        "## 7. Where things live",
        "## 8. Contributing rules",
    ]:
        assert heading in text, f"missing section: {heading}"

    # The three things the ticket promises: install, workflow, security.
    assert "python -m pytest tests/ -q" in text
    assert "python -m apex.coding.build_runner" in text or "apex/coding/build_runner.py" in text
    assert "Emergency stop" in text


def prose(text: str) -> str:
    """Drop fenced code blocks: prose must name real files, examples need not."""
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


def test_every_named_path_exists():
    text = prose(guide_text())
    paths = sorted(set(PATH_TOKEN.findall(text)))
    assert len(paths) >= 20, f"guide should name real files, found {len(paths)}"
    missing = [p for p in paths if not (ROOT / p).exists()]
    assert not missing, f"guide names missing paths: {missing}"


def test_every_module_command_resolves():
    text = guide_text()
    modules = sorted(set(MODULE_CMD.findall(text)))
    assert modules, "guide should document module commands"
    for module in modules:
        relative = Path(*module.split(".")).with_suffix(".py")
        assert (ROOT / relative).is_file(), f"{module} does not resolve to {relative}"
        assert "__main__" in (ROOT / relative).read_text(encoding="utf-8"), (
            f"{module} is documented as a command but has no __main__ entry point"
        )


def test_documented_defaults_match_adapters():
    text = guide_text()
    ollama = (ROOT / "apex/providers/ollama_adapter.py").read_text(encoding="utf-8")
    llamacpp = (ROOT / "apex/providers/llamacpp_adapter.py").read_text(encoding="utf-8")
    assert "127.0.0.1:11434" in ollama
    assert "127.0.0.1:8080" in llamacpp
    # Both ports are claimed in the provider table and both are real.
    claimed = set(PORT_CLAIM.findall(text))
    assert {"11434", "8080"} <= claimed, f"documented ports: {claimed}"
    for port in claimed:
        assert port in ollama or port in llamacpp, f"port {port} is not a real adapter default"
    assert "secret://" in text
    assert "secret://" in (ROOT / "apex/providers/secrets.py").read_text(encoding="utf-8")


def test_security_section_references_real_gates():
    text = guide_text()
    security = text.split("## 5. Security model", 1)[1].split("## 6.", 1)[0]
    for path in [
        "apex/tools/cmd_policy.py",
        "apex/server/workspaces.py",
        "apex/reasoning/validator.py",
        "apex/server/estop.py",
        "apex/server/takeover.py",
        "apex/providers/secrets.py",
        "apex/providers/audit_trail.py",
    ]:
        assert path in security, f"security section must cite {path}"
        assert (ROOT / path).is_file(), f"{path} missing from repo"

    # The claims made about the emergency stop match its implementation.
    estop = (ROOT / "apex/server/estop.py").read_text(encoding="utf-8")
    assert "def trip" in estop and "def reset" in estop
    # The command policy really refuses catastrophic commands.
    policy = (ROOT / "apex/tools/cmd_policy.py").read_text(encoding="utf-8")
    assert "CRITICAL" in policy


def test_ui_module_table_is_accurate():
    text = prose(guide_text())
    listed = set(PATH_TOKEN.findall(text))
    js_listed = {p for p in listed if p.startswith("ui/js/")}
    actual = {f"ui/js/{p.name}" for p in (ROOT / "ui" / "js").glob("*.js")}
    assert len(js_listed) >= 15, f"guide lists only {len(js_listed)} UI modules"
    assert js_listed <= actual, f"guide lists modules that do not exist: {sorted(js_listed - actual)}"
    assert (ROOT / "ui/index.html").is_file()


def test_no_placeholders_or_leaked_paths():
    text = guide_text()
    for marker in ("TODO", "TBD", "FIXME", "XXX", "lorem ipsum", "<insert", "[placeholder]"):
        assert marker.lower() not in text.lower(), f"placeholder found: {marker}"
    assert not re.search(r"[A-Za-z]:\\\\", text), "guide must not contain absolute Windows paths"
    assert "C:/Users" not in text
    assert len(text.split()) >= 1200, f"guide too thin: {len(text.split())} words"


def test_documented_inspection_command_runs():
    """Actually run one command the guide tells the user to run."""
    result = subprocess.run(
        [sys.executable, "-m", "apex.coding.build_detect", "."],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert isinstance(payload, dict) and payload, "build_detect returned no detection"
    assert payload.get("root") == "."
    assert isinstance(payload.get("systems"), list), payload
    assert isinstance(payload.get("errors"), dict), payload


def main() -> int:
    tests = [
        test_required_sections_present,
        test_every_named_path_exists,
        test_every_module_command_resolves,
        test_documented_defaults_match_adapters,
        test_security_section_references_real_gates,
        test_ui_module_table_is_accurate,
        test_no_placeholders_or_leaked_paths,
        test_documented_inspection_command_runs,
    ]
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")
    print(f"APEX-150 PASS: {len(tests)} checks - documented paths, commands, defaults and "
          "security gates verified against the real repository")
    print("APEX150_USER_GUIDE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
