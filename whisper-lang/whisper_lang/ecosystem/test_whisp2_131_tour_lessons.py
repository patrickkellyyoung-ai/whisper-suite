"""WHISP2-131-R2: Interactive 15-lesson Tour of Whisper test suite."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ecosystem import tour_lessons as T  # noqa: E402
from whisper_lang.ecosystem.tour_lessons import Lesson, TourError  # noqa: E402

TOKEN = "WHISP2-131-R2_OK"
MODULE_PATH = Path(T.__file__).resolve()


def test_validate_lessons_and_structure():
    report = T.validate_lessons()
    assert report["ok"] is True
    assert report["issues"] == []
    assert report["count"] == T.LESSON_COUNT == len(T.TOUR_LESSONS) == 15
    assert report["version"] == T.TOUR_VERSION == "2.0"
    numbers = [lesson.number for lesson in T.TOUR_LESSONS]
    assert numbers == list(range(1, 16))
    ids = T.lesson_ids()
    assert ids == [
        "hello", "variables", "arithmetic", "conditionals", "loops", "functions",
        "recursion", "lists", "dicts", "structs", "results", "match",
        "pipelines", "interop", "capstone",
    ]
    assert len(set(ids)) == 15
    assert all(isinstance(lesson, Lesson) for lesson in T.TOUR_LESSONS)
    for lesson in T.TOUR_LESSONS:
        assert lesson.goal and lesson.explanation and lesson.code
        assert lesson.expected_output and lesson.exercise and lesson.hint
        assert "fn main(" in lesson.code
        assert "```" not in lesson.code


def test_get_lesson_resolution_and_errors():
    assert T.get_lesson(1).id == "hello"
    assert T.get_lesson(15).id == "capstone"
    assert T.get_lesson("4").id == "conditionals"
    assert T.get_lesson("  dicts  ").id == "dicts"
    assert T.get_lesson("capstone").number == 15
    for bad in (0, -1, 16, 999):
        with pytest.raises(TourError, match="does not exist"):
            T.get_lesson(bad)
    with pytest.raises(TourError, match="unknown lesson"):
        T.get_lesson("no-such-lesson")
    with pytest.raises(TourError, match="unknown lesson"):
        T.get_lesson("")
    for bad in (True, False, None, 1.5, object()):
        with pytest.raises(TourError, match="number or id"):
            T.get_lesson(bad)


def test_every_lesson_runs_and_matches_expected_output():
    results = []
    for lesson in T.TOUR_LESSONS:
        result = T.run_lesson(lesson.number)
        assert result["ok"] is True, (lesson.id, result)
        assert result["error"] is None, lesson.id
        assert result["number"] == lesson.number
        assert result["id"] == lesson.id
        assert result["title"] == lesson.title
        assert result["output"] == lesson.expected_output, lesson.id
        assert result["expected"] == lesson.expected_output
        results.append(result)
    assert len(results) == 15
    # resolution by id produces the same lesson
    by_id = T.run_lesson("capstone")
    assert by_id["ok"] is True and by_id["number"] == 15


def test_run_all_report_progress_and_validation():
    calls = []

    def progress(result, index, total):
        calls.append((result["number"], index, total, result["ok"]))

    report = T.run_all(progress=progress)
    assert report["version"] == "2.0"
    assert report["total"] == 15
    assert report["passed"] == 15
    assert report["failed"] == 0
    assert report["all_passed"] is True
    assert len(report["results"]) == 15
    assert all(r["ok"] for r in report["results"])
    assert calls == [(n, n, 15, True) for n in range(1, 16)]
    plain = T.run_all()
    assert plain["all_passed"] is True and len(plain["results"]) == 15
    with pytest.raises(TourError, match="callable"):
        T.run_all(progress="not-callable")
    with pytest.raises(TourError, match="callable"):
        T.run_all(progress=42)


def test_normalize_output_and_format_result():
    norm = T.normalize_output
    assert norm("a\r\nb\r\n") == "a\nb"
    assert norm("a  \n b\t\n\n\n") == "a\n b"
    assert norm("") == ""
    assert norm("\n\n") == ""
    assert norm("line1\n\nline2") == "line1\n\nline2"
    assert norm("\nleading") == "\nleading"
    with pytest.raises(TourError, match="string"):
        norm(None)

    passed = T.run_lesson(1)
    text = T.format_result(passed)
    assert text == "Lesson 1 (hello): PASS"
    failed = {
        "number": 4, "id": "conditionals", "ok": False,
        "expected": "a,b", "output": "a,c", "error": "output did not match expected",
    }
    failure_text = T.format_result(failed)
    assert failure_text.startswith("Lesson 4 (conditionals): FAIL")
    assert "expected: 'a,b'" in failure_text
    assert "got:      'a,c'" in failure_text
    assert "error:    output did not match expected" in failure_text
    with pytest.raises(TourError):
        T.format_result("not-a-result")
    with pytest.raises(TourError):
        T.format_result({"number": 1})


def test_render_index_and_render_lesson():
    index = T.render_index()
    assert "Tour of Whisper v2.0 - 15 lessons" in index
    for lesson in T.TOUR_LESSONS:
        assert f"{lesson.number:>2}. {lesson.id} - {lesson.title}" in index
    listing = T.list_lessons()
    assert len(listing) == 15
    for entry, lesson in zip(listing, T.TOUR_LESSONS):
        assert entry == {
            "number": lesson.number, "id": lesson.id, "title": lesson.title,
            "goal": lesson.goal, "exercise": lesson.exercise,
        }
        assert "code" not in entry

    page = T.render_lesson("match")
    assert "Lesson 12: Pattern matching with match" in page
    assert "Goal: Map integer inputs to labels using match arms." in page
    assert "Explanation:" in page
    assert "```whisper" in page and "```text" not in page
    assert page.count("```") == 2
    assert "Exercise: Add a `case 2" in page
    assert "Hint: Insert the case before" in page
    assert "Expected output:" not in page

    revealed = T.render_lesson(12, show_expected=True)
    assert "Expected output:" in revealed
    assert "```text\nzero,one,many\n```" in revealed
    assert revealed.count("```") == 4
    for lesson in T.TOUR_LESSONS:
        rendered = T.render_lesson(lesson.number, show_expected=True)
        assert f"Lesson {lesson.number}: {lesson.title}" in rendered
        assert lesson.expected_output in rendered
        assert rendered.count("```") % 2 == 0
    with pytest.raises(TourError, match="boolean"):
        T.render_lesson(1, show_expected="yes")
    with pytest.raises(TourError):
        T.render_lesson(99)


def test_cli_list_show_run_and_json(capsys):
    assert T.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "15 lessons" in out and "capstone - Capstone: filter a list" in out

    assert T.main(["--list", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["version"] == "2.0"
    assert len(payload["lessons"]) == 15
    assert payload["lessons"][0]["id"] == "hello"

    assert T.main(["--show", "4"]) == 0
    shown = capsys.readouterr().out
    assert "Lesson 4: Branching with if / elif / else" in shown
    assert "Expected output:" in shown
    assert T.main(["--show", "4", "--no-expected"]) == 0
    hidden = capsys.readouterr().out
    assert "Expected output:" not in hidden and "Exercise:" in hidden

    assert T.main(["--show", "missing"]) == 2
    captured = capsys.readouterr()
    assert "error:" in captured.err and "unknown lesson" in captured.err

    assert T.main(["--run", "3"]) == 0
    ran = capsys.readouterr().out
    assert "Lesson 3 (arithmetic): PASS" in ran
    assert T.main(["--run", "3", "--json"]) == 0
    run_json = json.loads(capsys.readouterr().out)
    assert run_json["ok"] is True and run_json["output"] == "7 * 6 = 42\nsum=13"

    assert T.main(["--run", "99"]) == 2
    assert "error:" in capsys.readouterr().err

    assert T.main(["--run-all"]) == 0
    all_out = capsys.readouterr().out
    assert all_out.count(": PASS") == 15
    assert "Passed 15/15" in all_out

    assert T.main(["--run-all", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["all_passed"] is True
    assert report["total"] == 15 and report["passed"] == 15
    assert len(report["results"]) == 15


def test_interactive_session_commands_and_errors():
    outputs: list[str] = []
    prompts: list[str] = []
    commands = iter([
        "", "help", "list", "show 1", "show", "show 99",
        "run 2", "run 99", "bogus", "run-all", "quit",
    ])

    def feed(prompt: str) -> str:
        prompts.append(prompt)
        return next(commands)

    rc = T.interactive(input_fn=feed, output_fn=outputs.append)
    assert rc == 0
    assert prompts and all(p == "tour> " for p in prompts)
    joined = "\n".join(outputs)
    assert "Tour of Whisper v2.0 - 15 lessons" in joined
    assert "Type `help` for commands" in joined
    assert "Commands: list | show <lesson> | run <lesson> | run-all | help | quit" in joined
    assert "Lesson 1: Hello, Whisper" in joined
    assert "usage: show <lesson>" in joined
    assert "error: lesson 99 does not exist" in joined
    assert "Lesson 2 (variables): PASS" in joined
    assert "unknown command: bogus" in joined
    assert "Passed 15/15" in joined
    assert outputs[-1] == "Tour ended."


def test_interactive_handles_eof_and_keyboard_interrupt():
    for exc in (EOFError, KeyboardInterrupt):
        outputs: list[str] = []

        def stop(prompt: str, _exc=exc) -> str:
            raise _exc()

        assert T.interactive(input_fn=stop, output_fn=outputs.append) == 0
        assert outputs[-1] == "Tour ended."
        assert any("Tour of Whisper" in line for line in outputs)


def test_cli_subprocess_run_all_real_process():
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.run(
        [sys.executable, str(MODULE_PATH), "--run-all", "--json"],
        capture_output=True, text=True, encoding="utf-8", timeout=60, env=env,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["all_passed"] is True
    assert report["passed"] == report["total"] == 15
    proc_single = subprocess.run(
        [sys.executable, str(MODULE_PATH), "--run", "15"],
        capture_output=True, text=True, encoding="utf-8", timeout=60, env=env,
    )
    assert proc_single.returncode == 0, proc_single.stderr
    assert "Lesson 15 (capstone): PASS" in proc_single.stdout
    proc_bad = subprocess.run(
        [sys.executable, str(MODULE_PATH), "--run", "0"],
        capture_output=True, text=True, encoding="utf-8", timeout=60, env=env,
    )
    assert proc_bad.returncode == 2
    assert "error:" in proc_bad.stderr


def main() -> int:
    rc = pytest.main([str(Path(__file__)), "-q", "-p", "no:cacheprovider"])
    if rc == pytest.ExitCode.OK:
        print(TOKEN)
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
