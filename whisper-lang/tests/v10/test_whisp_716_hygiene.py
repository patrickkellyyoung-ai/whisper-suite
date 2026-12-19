"""WHISP-716: all-examples `whisper fmt --check` & `whisper lint` hygiene gate.

Every ``examples/**/*.wh`` file must satisfy:

* **Lint hygiene (all files):** zero error-severity findings (tab
  indentation), zero trailing-whitespace warnings, exactly one
  trailing newline.
* **Long-line budget:** ``line exceeds 100 chars`` warnings only in
  the baseline files below, never above the recorded count (the
  baseline ratchets down as examples are cleaned up; new long lines
  anywhere fail the gate).
* **Format check (indent-owned files):** files the v2 formatter owns
  end-to-end — indent-classified, excluding the two known
  paren-continuation layouts (``web_ai_chat.wh``,
  ``whisper_command_center.wh``, whose multi-line call/string
  continuations the layout formatter does not yet own) — must be
  byte-identical under ``format_source`` (i.e. ``whisper fmt
  --check`` clean). Brace-style examples are held to the lint rules
  above; their layout ownership is tracked separately.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.cli.main import lint_source, main as cli_main  # noqa: E402
from whisper_lang.tools.formatter_v2 import format_source  # noqa: E402

EXAMPLES = ROOT / "examples"

# Recorded long-line warning counts per file (ratchet: only decreases).
LONG_LINE_BASELINE = {
    "auto_backup.wh": 1,
    "calculator.wh": 1,
    "canvas_bouncer.wh": 18,
    "gui_calculator.wh": 3,
    "gui_sysmon.wh": 3,
    "live_showcase.wh": 1,
    "page_enhancer.wh": 1,
    "research_agent.wh": 1,
    "sales_report.wh": 3,
    "uptime_monitor.wh": 1,
    "whisper_command_center.wh": 20,
}

# Paren-continuation layouts (multi-line call args / string concat)
# not yet owned by the layout formatter; held to lint hygiene only.
CONTINUATION_EXEMPT = {"web_ai_chat.wh", "whisper_command_center.wh"}


def _examples() -> list[Path]:
    return sorted(EXAMPLES.rglob("*.wh"))


def _is_brace_style(text: str) -> bool:
    return any(line.strip().endswith("{") or line.strip().startswith("}")
               for line in text.splitlines())


def test_discovery():
    files = _examples()
    assert len(files) >= 25, f"expected the full examples corpus, found {len(files)}"


def test_no_lint_errors_or_trailing_whitespace():
    offenders = []
    for path in _examples():
        text = path.read_text(encoding="utf-8")
        for severity, message in lint_source(text):
            if severity == "error" or "trailing whitespace" in message:
                offenders.append(f"{path.name}: {message}")
    assert offenders == [], "lint hygiene violations:\n" + "\n".join(offenders)


def test_long_line_budget():
    over = []
    for path in _examples():
        text = path.read_text(encoding="utf-8")
        count = sum(1 for _sev, msg in lint_source(text) if "exceeds" in msg)
        allowed = LONG_LINE_BASELINE.get(path.name, 0)
        if count > allowed:
            over.append(f"{path.name}: {count} long lines > baseline {allowed}")
    assert over == [], "long-line budget exceeded:\n" + "\n".join(over)


def test_single_trailing_newline():
    bad = [p.name for p in _examples()
           if not p.read_text(encoding="utf-8").endswith("\n")
           or p.read_text(encoding="utf-8").endswith("\n\n")]
    assert bad == [], f"files without exactly one trailing newline: {bad}"


def test_indent_owned_examples_fmt_clean():
    dirty = []
    for path in _examples():
        text = path.read_text(encoding="utf-8")
        if _is_brace_style(text) or path.name in CONTINUATION_EXEMPT:
            continue
        if format_source(text) != text:
            dirty.append(path.name)
    assert dirty == [], f"indent-owned examples failing fmt --check: {dirty}"


def test_cli_fmt_check_gate(tmp_path, capsys):
    owned = next(p for p in _examples() if p.name == "calculator.wh")
    assert cli_main(["fmt", str(owned), "--check"]) == 0
    messy = tmp_path / "messy.wh"
    messy.write_text("fn main():\n        print(1)\n", encoding="utf-8")
    assert cli_main(["fmt", str(messy), "--check"]) == 1
    assert cli_main(["fmt", str(messy)]) == 0
    assert messy.read_text(encoding="utf-8") == "fn main():\n    print(1)\n"
    capsys.readouterr()


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: all examples lint-clean; indent-owned examples fmt-clean; budgets held")
        print("WHISP-716 PASS: all-examples `whisper fmt --check` & `whisper lint` hygiene gate")
    raise SystemExit(rc)
