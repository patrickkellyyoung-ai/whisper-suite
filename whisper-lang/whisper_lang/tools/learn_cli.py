"""Guided lessons executed by the actual standalone Whisper parser and VM."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from whisper_lang.runtime.pyimport import execute_wh_with_pyimport


@dataclass(frozen=True)
class Lesson:
    title: str
    explanation: str
    source: str
    expected: object


LESSONS = (
    Lesson("Your first value", "main returns a value. Multiplication precedes addition.",
           "fn main():\n    return 6 * 7\n", 42),
    Lesson("Named values", "let binds a value; strings can be combined.",
           'fn main():\n    let name = "Whisper"\n    return "Hello, " + name\n', "Hello, Whisper"),
    Lesson("Mutable values", "var names can be updated using compound assignment.",
           "fn main():\n    var count = 1\n    count += 2\n    count = count * 3\n    return count\n", 9),
    Lesson("Comparisons", "Comparisons and logical operators produce a boolean.",
           "fn main():\n    return (2 < 3) and not (5 < 4)\n", True),
    Lesson("Reusable functions", "Functions accept arguments and can call each other.",
           "fn double(value):\n    return value * 2\n\nfn main():\n    return double(21)\n", 42),
    Lesson("Python interop", "pyimport loads an installed Python module through the real bridge.",
           "pyimport math\n\nfn main():\n    return math.sqrt(144)\n", 12.0),
)


class LessonError(ValueError):
    pass


def verify_lesson(number: int, source: str | None = None):
    if type(number) is not int or not 1 <= number <= len(LESSONS):
        raise LessonError(f"lesson must be 1..{len(LESSONS)}")
    lesson = LESSONS[number - 1]
    actual = execute_wh_with_pyimport(lesson.source if source is None else source)
    if type(actual) is not type(lesson.expected) or actual != lesson.expected:
        raise LessonError(f"lesson {number} expects {lesson.expected!r} ({type(lesson.expected).__name__}); got {actual!r}")
    return actual


def _show(number):
    lesson = LESSONS[number - 1]
    print(f"\nLesson {number}/{len(LESSONS)}: {lesson.title}")
    print(lesson.explanation)
    print(lesson.source)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lesson", type=int, choices=range(1, len(LESSONS) + 1))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="execute all built-in lessons without prompts")
    group.add_argument("--list", action="store_true")
    group.add_argument("--check", type=Path, help="execute your .wh solution for --lesson")
    args = parser.parse_args(argv)
    if args.check is not None and args.lesson is None:
        parser.error("--check requires --lesson")
    if args.all and args.lesson is not None:
        parser.error("--all cannot select a single lesson")
    if args.list:
        for number, lesson in enumerate(LESSONS, 1):
            print(f"{number}. {lesson.title}")
        return 0
    try:
        if args.check is not None:
            actual = verify_lesson(args.lesson, args.check.read_text(encoding="utf-8"))
            print(f"Lesson {args.lesson} verified: {actual!r}")
            return 0
        for number in range(args.lesson or 1, len(LESSONS) + 1):
            _show(number)
            if not args.all:
                while True:
                    answer = input("Enter/r: run this lesson; q: quit: ").strip().lower()
                    if answer in ("q", "quit"):
                        print("Tutorial stopped; no further lessons executed.")
                        return 0
                    if answer in ("", "r", "run"):
                        break
                    print("Choose Enter/r to run, or q to quit.")
            actual = verify_lesson(number)
            print(f"Verified lesson {number}: {actual!r}")
        print("Tutorial complete: every displayed lesson executed successfully.")
        return 0
    except (OSError, EOFError, SyntaxError, ValueError, KeyError, NameError, TypeError, ZeroDivisionError) as exc:
        print(f"learn: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
