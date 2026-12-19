"""WHISP-634: REPL v2 multi-line & ``pyimport`` session QA suite.

These tests drive the real :class:`whisper_lang.vm.repl_v2.ReplSession` one input
line at a time -- exactly as a terminal would -- and assert on what the session
prints, how it buffers, and what survives between inputs. Nothing is mocked: the
session executes each completed buffer through the full-language runtime.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.repl_v2 import (  # noqa: E402
    HELP_TEXT,
    ReplQuit,
    ReplSession,
    run_repl,
)

PASS_TOKEN = "WHISP-634 PASS"


def drive(session: ReplSession, *lines: str) -> list[str]:
    """Feed lines in order and concatenate every output the session returns."""
    out: list[str] = []
    for line in lines:
        out.extend(session.feed(line))
    return out


# --------------------------------------------------------------------------- #
# Multi-line buffering
# --------------------------------------------------------------------------- #


def test_prompt_switches_to_continuation_while_buffering() -> None:
    session = ReplSession()
    assert session.prompt() == ">> "
    assert session.pending is False
    session.feed("let xs = [1,")
    assert session.pending is True
    assert session.prompt() == ".. "
    session.feed("2]")
    assert session.pending is False
    assert session.prompt() == ">> "


def test_function_block_needs_a_blank_line_to_execute() -> None:
    session = ReplSession()
    assert session.feed("fn double(n):") == []
    assert session.feed("    return n * 2") == []
    assert session.pending is True
    assert session.feed("") == []
    assert session.pending is False
    assert session.env["double"](21) == 42


def test_dedent_line_flushes_block_then_runs_itself() -> None:
    session = ReplSession()
    session.feed("fn seven():")
    assert session.feed("    return 7") == []
    # A non-indented line closes the block and is then evaluated as fresh input.
    assert session.feed("seven()") == ["7"]
    assert session.pending is False


def test_nested_if_else_inside_function_block() -> None:
    session = ReplSession()
    out = drive(
        session,
        "fn sign(n):",
        "    if n > 0:",
        '        return "pos"',
        "    elif n < 0:",
        '        return "neg"',
        "    else:",
        '        return "zero"',
        "",
    )
    assert out == []
    assert session.feed("sign(5)") == ["'pos'"]
    assert session.feed("sign(-5)") == ["'neg'"]
    assert session.feed("sign(0)") == ["'zero'"]


def test_bracket_continuation_for_list_and_dict() -> None:
    session = ReplSession()
    assert session.feed("let xs = [1,") == []
    assert session.feed("     2,") == []
    assert session.feed("     3]") == []
    assert session.feed("xs") == ["[1, 2, 3]"]

    assert session.feed('let d = {"a": 1,') == []
    assert session.feed('    "b": 2}') == []
    assert session.feed("d") == ["{'a': 1, 'b': 2}"]


def test_trailing_operator_continuation_joins_flat() -> None:
    session = ReplSession()
    assert session.feed("let total = 40 +") == []
    assert session.feed("2") == []
    assert session.feed("total") == ["42"]
    assert session.feed("let ratio = 7 *") == []
    assert session.feed("6") == []
    assert session.feed("ratio") == ["42"]


def test_unterminated_string_continuation() -> None:
    session = ReplSession()
    assert session.feed('let label = "multi') == []
    assert session.feed('line"') == []
    assert session.feed("label") == ["'multi line'"]


def test_flush_reports_pending_buffer_on_demand() -> None:
    session = ReplSession()
    session.feed("fn late():")
    session.feed("    return 99")
    assert session.pending is True
    assert session.flush() == []
    assert session.pending is False
    assert session.flush() == []  # nothing left to flush
    assert session.feed("late()") == ["99"]


# --------------------------------------------------------------------------- #
# State across inputs
# --------------------------------------------------------------------------- #


def test_session_state_carries_across_inputs() -> None:
    session = ReplSession()
    session.feed("let base = 10")
    session.feed("fn scale(v):")
    session.feed("    return v * base")
    session.feed("")
    assert session.feed("scale(4)") == ["40"]
    # A new binding of the same name replaces the session variable...
    session.feed("let base = 3")
    assert session.feed("base") == ["3"]
    # ...while the function keeps the environment it was defined in.
    assert session.feed("scale(4)") == ["40"]
    # A function defined after the rebinding sees the new value.
    drive(session, "fn scale_new(v):", "    return v * base", "")
    assert session.feed("scale_new(4)") == ["12"]


def test_seeded_environment_is_visible() -> None:
    session = ReplSession(env={"seed_value": 7})
    assert session.feed("seed_value") == ["7"]


def test_bare_expression_echo_of_single_argument_call() -> None:
    # Regression: the subset interpreter used to parse `f(x)` as the bare name
    # `f` and echo the function object instead of calling it.
    session = ReplSession()
    drive(session, "fn triple(n):", "    return n * 3", "")
    assert session.feed("triple(4)") == ["12"]
    assert session.feed("triple(len([1, 2]))") == ["6"]


# --------------------------------------------------------------------------- #
# pyimport sessions
# --------------------------------------------------------------------------- #


def test_pyimport_module_is_available_in_later_inputs() -> None:
    session = ReplSession()
    assert session.feed("pyimport math") == []
    assert session.feed("math.sqrt(16)") == ["4.0"]
    assert session.feed("math.floor(2.9)") == ["2"]
    assert "math: module" in "\n".join(session.feed(":vars"))


def test_pyimport_alias_round_trips_through_json() -> None:
    session = ReplSession()
    assert session.feed("pyimport json as j") == []
    assert session.feed("j.loads(j.dumps([1, 2, 3]))") == ["[1, 2, 3]"]
    assert session.feed('j.dumps({"k": 5})') == ["""'{"k": 5}'"""]


def test_pyimport_inside_multiline_function_body() -> None:
    session = ReplSession()
    session.feed("pyimport math")
    drive(
        session,
        "fn hyp(a, b):",
        "    return math.sqrt(a * a + b * b)",
        "",
    )
    assert session.feed("hyp(3, 4)") == ["5.0"]
    # The import is usable inside a second block defined after the first.
    drive(
        session,
        "fn circle_area(r):",
        "    return math.pi * r * r",
        "",
    )
    area = session.feed("circle_area(2)")[0]
    assert abs(float(area) - 12.566370614359172) < 1e-12


def test_pyimport_of_missing_module_errors_without_killing_session() -> None:
    session = ReplSession()
    out = session.feed("pyimport does_not_exist_xyz")
    assert len(out) == 1 and out[0].startswith("Error:")
    assert "ModuleNotFoundError" in out[0]
    assert session.feed("1 + 1") == ["2"]


def test_reset_clears_pyimport_names() -> None:
    session = ReplSession()
    session.feed("pyimport math")
    assert session.feed(":reset") == ["environment reset"]
    assert session.feed(":vars") == ["(no variables)"]
    out = session.feed("math.sqrt(4)")
    assert out and out[0].startswith("Error:")


def test_pyimport_in_one_session_does_not_leak_into_another() -> None:
    first = ReplSession()
    first.feed("pyimport math")
    second = ReplSession()
    out = second.feed("math.sqrt(4)")
    assert out and out[0].startswith("Error:")
    assert "math" not in second.env


# --------------------------------------------------------------------------- #
# Commands, errors, files
# --------------------------------------------------------------------------- #


def test_vars_and_type_reflect_multiline_results() -> None:
    session = ReplSession()
    session.feed("let xs = [1,")
    session.feed("2]")
    listing = "\n".join(session.feed(":vars"))
    assert "xs: List = [1, 2]" in listing
    assert session.feed(":type xs") == ["xs: List = [1, 2]"]
    assert session.feed(":type len(xs)") == ["len(xs): Int = 2"]


def test_error_recovery_keeps_the_session_usable() -> None:
    session = ReplSession()
    out = session.feed("missing_name + 1")
    assert out and out[0].startswith("Error:")
    assert session.feed("let ok = 5") == []
    assert session.feed("ok") == ["5"]


def test_history_records_one_entry_per_completed_buffer() -> None:
    session = ReplSession()
    session.feed("pyimport math")
    drive(session, "fn area(r):", "    return math.pi * r * r", "")
    history = session.feed(":history")
    assert history == ["1: pyimport math", "2: fn area(r):"]


def test_load_runs_a_file_in_the_session(tmp_path: Path) -> None:
    script = tmp_path / "session_lib.wh"
    script.write_text(
        "let factor = 3\n"
        "fn scaled(v):\n"
        "    return v * factor\n"
        "print(scaled(5))\n",
        encoding="utf-8",
    )
    session = ReplSession()
    out = session.feed(f":load {script}")
    assert out[0] == "15"
    assert out[-1] == f"loaded {script}"
    assert session.feed("scaled(2)") == ["6"]
    assert session.feed("factor") == ["3"]

    missing = session.feed(f":load {tmp_path / 'nope.wh'}")
    assert missing and missing[0].startswith("Error: file not found")


def test_quit_and_exit_raise_repl_quit() -> None:
    for command in (":quit", ":exit", ":q"):
        session = ReplSession()
        with pytest.raises(ReplQuit):
            session.feed(command)


def test_help_lists_the_session_commands() -> None:
    session = ReplSession()
    help_lines = session.feed(":help")
    assert help_lines == HELP_TEXT.splitlines()
    joined = "\n".join(help_lines)
    for command in (":vars", ":type", ":load", ":reset", ":history", ":quit"):
        assert command in joined


# --------------------------------------------------------------------------- #
# run_repl driver
# --------------------------------------------------------------------------- #


def test_run_repl_streams_prompts_and_multiline_output() -> None:
    script = (
        "pyimport math\n"
        "let r = 2\n"
        "fn area(v):\n"
        "    return math.pi * v * v\n"
        "\n"
        "area(r)\n"
        "1 + 1\n"
        ":quit\n"
    )
    out = io.StringIO()
    assert run_repl(io.StringIO(script), out) == 0
    text = out.getvalue()
    assert text.startswith(">> ")
    assert ".. " in text  # continuation prompt for the multi-line block
    assert "12.566370614359172" in text
    assert text.endswith(">> ")  # prompt written before EOF ends the loop


def test_run_repl_flushes_an_unfinished_buffer_at_eof() -> None:
    out = io.StringIO()
    assert run_repl(io.StringIO("let pending = 5\npending + 1\n"), out) == 0
    assert "6" in out.getvalue()


def main() -> int:
    import inspect

    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and inspect.isfunction(fn)
    ]
    for name, fn in tests:
        if "tmp_path" in inspect.signature(fn).parameters:
            import tempfile

            with tempfile.TemporaryDirectory() as tmp:
                fn(Path(tmp))
        else:
            fn()
        print(f"ok   {name}")
    print(f"{PASS_TOKEN} all {len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
