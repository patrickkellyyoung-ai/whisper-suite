"""Interactive 15-lesson 'Tour of Whisper' tutorial suite (WHISP2-131-R2).

Each lesson teaches one part of Whisper Lang v2.0 with a real, runnable `.wh`
program whose captured stdout is compared against the lesson's expected output.
The module works as a library, a CLI, and an interactive REPL:

    python tour_lessons.py --list
    python tour_lessons.py --show 4
    python tour_lessons.py --run 1
    python tour_lessons.py --run-all --json
    python tour_lessons.py            # interactive tour> prompt
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.full_runtime import run_whisper_program  # noqa: E402

TOUR_VERSION = "2.0"
LESSON_COUNT = 15

__all__ = [
    "TOUR_VERSION",
    "LESSON_COUNT",
    "Lesson",
    "TourError",
    "TOUR_LESSONS",
    "normalize_output",
    "get_lesson",
    "lesson_ids",
    "list_lessons",
    "run_lesson",
    "run_all",
    "render_lesson",
    "render_index",
    "format_result",
    "validate_lessons",
    "build_parser",
    "interactive",
    "main",
]


class TourError(ValueError):
    """Invalid lesson reference or bad tour input."""


@dataclass(frozen=True)
class Lesson:
    """One self-contained tutorial lesson."""

    number: int
    id: str
    title: str
    goal: str
    explanation: str
    code: str
    expected_output: str
    exercise: str
    hint: str


TOUR_LESSONS: tuple[Lesson, ...] = (
    Lesson(
        number=1,
        id="hello",
        title="Hello, Whisper",
        goal="Run your first Whisper program and print text.",
        explanation=(
            "Every Whisper program starts at `fn main():`. Statements are indented with "
            "spaces and `print(...)` writes a line to stdout. No imports or boilerplate "
            "are needed for a first program."
        ),
        code='fn main():\n    print("hello whisper")\n',
        expected_output="hello whisper",
        exercise="Change the greeting to print `hello swarm` instead.",
        hint="Edit the string passed to print() inside main().",
    ),
    Lesson(
        number=2,
        id="variables",
        title="Bindings and basic types",
        goal="Store values with let/var and inspect int, float, and str.",
        explanation=(
            "`let` creates a binding and `var` marks one you intend to change. Whisper "
            "infers int, float, str, and bool, and optional annotations like `let ratio: "
            "float = 1.5` document the type. String interpolation with `{name}` embeds "
            "values inside a message."
        ),
        code=(
            'fn main():\n'
            '    let name = "whisper"\n'
            '    var count = 0\n'
            '    count = count + 2\n'
            '    let ratio: float = 1.5\n'
            '    print("{name} {count} {ratio}")\n'
        ),
        expected_output="whisper 2 1.5",
        exercise="Add a `let version = 2` binding and include it in the printed line.",
        hint="Bind the value then add ` v{version}` to the format string.",
    ),
    Lesson(
        number=3,
        id="arithmetic",
        title="Arithmetic and string building",
        goal="Use arithmetic operators and interpolation in expressions.",
        explanation=(
            "Whisper supports `+ - * / %` on numbers and `+` on strings. Format strings "
            "can contain full expressions such as `{a * b}`, which keeps output readable "
            "without manual str() calls."
        ),
        code=(
            'fn main():\n'
            '    let a = 7\n'
            '    let b = 6\n'
            '    print("{a} * {b} = {a * b}")\n'
            '    print("sum=" + str(a + b))\n'
        ),
        expected_output="7 * 6 = 42\nsum=13",
        exercise="Print the remainder `a % 4` on a new line.",
        hint='Add `print("rem={a % 4}")` after the sum line.',
    ),
    Lesson(
        number=4,
        id="conditionals",
        title="Branching with if / elif / else",
        goal="Classify values with indentation-based conditionals.",
        explanation=(
            "Conditions use `if`, `elif`, and `else` blocks with indentation instead of "
            "braces. Each branch can return early or run statements. Use `not` rather "
            "than `!` for negation in the VM."
        ),
        code=(
            'fn classify(n: int) -> str:\n'
            '    if n < 0:\n'
            '        return "neg"\n'
            '    elif n == 0:\n'
            '        return "zero"\n'
            '    else:\n'
            '        return "pos"\n'
            '\n'
            'fn main():\n'
            '    print(classify(-2) + "," + classify(0) + "," + classify(5))\n'
        ),
        expected_output="neg,zero,pos",
        exercise="Add a branch that returns `big` when n is greater than 100.",
        hint="Insert `elif n > 100:` before the final else arm.",
    ),
    Lesson(
        number=5,
        id="loops",
        title="Repeating work with for and while",
        goal="Iterate over a list and run a counted while loop.",
        explanation=(
            "`for item in items:` walks a list, and `while cond:` repeats until the "
            "condition becomes false. Accumulator variables are updated with assignment; "
            "this works in the transpiled runtime and keeps loops easy to follow."
        ),
        code=(
            'fn main():\n'
            '    let xs = [2, 4, 6]\n'
            '    let total = 0\n'
            '    for x in xs:\n'
            '        total = total + x\n'
            '    let i = 0\n'
            '    while i < 3:\n'
            '        i = i + 1\n'
            '    print("total={total} i={i}")\n'
        ),
        expected_output="total=12 i=3",
        exercise="Add 10 to total using a second for loop over [3, 7].",
        hint="Loop over the list and add each element to total before printing.",
    ),
    Lesson(
        number=6,
        id="functions",
        title="Defining and calling functions",
        goal="Write typed functions and compose them from main.",
        explanation=(
            "Functions are declared with `fn name(param: type) -> return_type:` and "
            "ended with `return`. Functions can live in any order in the file; main() "
            "calls them like ordinary values."
        ),
        code=(
            'fn add(a: int, b: int) -> int:\n'
            '    return a + b\n'
            '\n'
            'fn greet(who: str) -> str:\n'
            '    return "hi " + who\n'
            '\n'
            'fn main():\n'
            '    print(add(2, 3))\n'
            '    print(greet("swarm"))\n'
        ),
        expected_output="5\nhi swarm",
        exercise="Add `fn triple(n: int) -> int:` that returns n * 3 and print triple(7).",
        hint="Define triple below greet and call `print(triple(7))` from main.",
    ),
    Lesson(
        number=7,
        id="recursion",
        title="Recursion with base cases",
        goal="Implement factorial recursively.",
        explanation=(
            "A recursive function calls itself with a smaller input and uses an early "
            "`if` base case to stop. Whisper functions are real Python-level calls in "
            "the VM, so recursion works naturally."
        ),
        code=(
            'fn fact(n: int) -> int:\n'
            '    if n <= 1:\n'
            '        return 1\n'
            '    return n * fact(n - 1)\n'
            '\n'
            'fn main():\n'
            '    print(fact(5))\n'
        ),
        expected_output="120",
        exercise="Add a recursive `fn total(n: int) -> int:` that sums 1..n and print total(10).",
        hint="Base case n <= 0 returns 0; otherwise return n + total(n - 1).",
    ),
    Lesson(
        number=8,
        id="lists",
        title="Lists: build, append, and measure",
        goal="Mutate a list and aggregate its values.",
        explanation=(
            "List literals use `[...]`. Lists support `.append(x)`, indexing `xs[0]`, "
            "iteration, and `len(xs)`. This lesson starts with three numbers, appends a "
            "fourth, then sums everything in a loop."
        ),
        code=(
            'fn main():\n'
            '    let xs = [1, 2, 3]\n'
            '    xs.append(4)\n'
            '    let total = 0\n'
            '    for x in xs:\n'
            '        total = total + x\n'
            '    print("{len(xs)} items total={total}")\n'
        ),
        expected_output="4 items total=10",
        exercise="Append 6 as well and confirm the count and total update.",
        hint="Add `xs.append(6)` next to the existing append call.",
    ),
    Lesson(
        number=9,
        id="dicts",
        title="Dictionaries and key access",
        goal="Create a dictionary, update a key, and read values.",
        explanation=(
            "Dictionary literals use `{ \"key\": value }`. Keys can be read with "
            "`d[\"key\"]` and updated by assignment `d[\"key\"] = value`. Interpolation "
            "accepts quoted keys, e.g. `{scores['ada']}`."
        ),
        code=(
            'fn main():\n'
            '    let scores = {"ada": 10, "bob": 7}\n'
            '    scores["ada"] = 11\n'
            '    print("{scores[\'ada\']},{scores[\'bob\']}")\n'
        ),
        expected_output="11,7",
        exercise="Add a new key `cy` with value 9 and print it on a second line.",
        hint='Assign `scores["cy"] = 9` and print `{scores[\'cy\']}`.',
    ),
    Lesson(
        number=10,
        id="structs",
        title="Struct declarations and literals",
        goal="Group related fields in a struct and read them.",
        explanation=(
            "Declare a struct with named fields: `struct Point { x: int, y: int }`. "
            "Construct values with `Point { x: 3, y: 4 }` and access fields with dot "
            "syntax; interpolation can print `{p.x}` directly."
        ),
        code=(
            'struct Point {\n'
            '    x: int,\n'
            '    y: int,\n'
            '}\n'
            '\n'
            'fn main():\n'
            '    let p = Point { x: 3, y: 4 }\n'
            '    print("x={p.x} y={p.y}")\n'
        ),
        expected_output="x=3 y=4",
        exercise="Add a `z: int` field, construct Point { x: 1, y: 2, z: 3 }, and print z.",
        hint="Add the field to the struct and literal, then print `{p.z}`.",
    ),
    Lesson(
        number=11,
        id="results",
        title="Ok/Err and safe results",
        goal="Return Ok or Err from a function and branch on the result.",
        explanation=(
            "`Ok(value)` and `Err(message)` represent success and failure. Results "
            "expose `.is_ok()`, `.is_err()`, and `.unwrap()`. Returning Err instead of "
            "raising lets callers decide how to handle bad input."
        ),
        code=(
            'fn half_if_even(n: int) -> Result:\n'
            '    if n % 2 == 0:\n'
            '        return Ok(n / 2)\n'
            '    return Err("odd")\n'
            '\n'
            'fn main():\n'
            '    let good = half_if_even(42)\n'
            '    let bad = half_if_even(7)\n'
            '    if good.is_ok():\n'
            '        print("half={good.unwrap()}")\n'
            '    print("err={bad.is_err()}")\n'
        ),
        expected_output="half=21.0\nerr=True",
        exercise="Call half_if_even(8) and print its unwrapped value.",
        hint="Create `let eight = half_if_even(8)` and print `eight.unwrap()`.",
    ),
    Lesson(
        number=12,
        id="match",
        title="Pattern matching with match",
        goal="Map integer inputs to labels using match arms.",
        explanation=(
            "`match expr:` introduces a set of indented `case value:` arms. Literal "
            "cases handle specific values and `case _:` is the wildcard fallback. Each "
            "arm can return, so match fits neatly inside helper functions."
        ),
        code=(
            'fn label(n: int) -> str:\n'
            '    match n:\n'
            '        case 0:\n'
            '            return "zero"\n'
            '        case 1:\n'
            '            return "one"\n'
            '        case _:\n'
            '            return "many"\n'
            '\n'
            'fn main():\n'
            '    print(label(0) + "," + label(1) + "," + label(5))\n'
        ),
        expected_output="zero,one,many",
        exercise="Add a `case 2: return \"two\"` arm and print label(2).",
        hint="Insert the case before `case _:` and extend the print call.",
    ),
    Lesson(
        number=13,
        id="pipelines",
        title="Chaining with the pipeline operator",
        goal="Feed values through multiple functions with |>.",
        explanation=(
            "`x |> f` calls `f(x)`, and pipelines chain left-to-right: `x |> f |> g` "
            "means g(f(x)). Pipelines make data transformations read in execution order."
        ),
        code=(
            'fn double(x: int) -> int:\n'
            '    return x * 2\n'
            '\n'
            'fn inc(x: int) -> int:\n'
            '    return x + 1\n'
            '\n'
            'fn main():\n'
            '    print(5 |> double |> inc)\n'
        ),
        expected_output="11",
        exercise="Add `fn square(x: int) -> int:` returning x*x and compute `3 |> inc |> square`.",
        hint="Define square and print the new pipeline expression.",
    ),
    Lesson(
        number=14,
        id="interop",
        title="Host Python interop with pyimport",
        goal="Call a Python standard-library function from Whisper.",
        explanation=(
            "`pyimport module as alias` imports a host Python module for interop. This "
            "lesson uses `math.floor` to round a float down. Pure `.wh` programs do not "
            "need pyimport; it is available when bridging to an existing Python stack."
        ),
        code=(
            'pyimport math as host_math\n'
            '\n'
            'fn main():\n'
            '    print(host_math.floor(3.7))\n'
        ),
        expected_output="3",
        exercise="Print `host_math.sqrt(16)` on a second line.",
        hint="Add `print(host_math.sqrt(16))` inside main.",
    ),
    Lesson(
        number=15,
        id="capstone",
        title="Capstone: filter a list",
        goal="Combine lists, loops, conditionals, and formatting in one program.",
        explanation=(
            "The capstone pulls the tour together: create a numeric list, build a new "
            "list in a loop with an `if` filter, and print both the result and its "
            "length. You now have the core vocabulary to write real `.wh` tools."
        ),
        code=(
            'fn main():\n'
            '    let nums = [1, 2, 3, 4, 5, 6]\n'
            '    let evens = []\n'
            '    for n in nums:\n'
            '        if n % 2 == 0:\n'
            '            evens.append(n)\n'
            '    print("evens=" + str(evens) + " count=" + str(len(evens)))\n'
        ),
        expected_output="evens=[2, 4, 6] count=3",
        exercise="Collect numbers greater than 3 into a new list and print them.",
        hint="Create `let big = []`, append when n > 3, then print big and len(big).",
    ),
)


def normalize_output(text: str) -> str:
    """Normalize line endings and trailing whitespace for output comparison."""
    if not isinstance(text, str):
        raise TourError("output must be a string")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines = [line.rstrip() for line in lines]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def get_lesson(ref: int | str) -> Lesson:
    """Resolve a lesson by 1-based number or lesson id."""
    if isinstance(ref, bool):
        raise TourError("lesson reference must be a number or id string, not bool")
    if isinstance(ref, int):
        for lesson in TOUR_LESSONS:
            if lesson.number == ref:
                return lesson
        raise TourError(f"lesson {ref} does not exist; choose 1..{LESSON_COUNT}")
    if isinstance(ref, str):
        key = ref.strip()
        if key.isdigit():
            return get_lesson(int(key))
        for lesson in TOUR_LESSONS:
            if lesson.id == key:
                return lesson
        ids = ", ".join(lesson.id for lesson in TOUR_LESSONS)
        raise TourError(f"unknown lesson {ref!r}; valid ids: {ids}")
    raise TourError("lesson reference must be a number or id string")


def lesson_ids() -> list[str]:
    """Lesson ids in tour order."""
    return [lesson.id for lesson in TOUR_LESSONS]


def list_lessons() -> list[dict[str, Any]]:
    """Lightweight index entries for all lessons."""
    return [
        {
            "number": lesson.number,
            "id": lesson.id,
            "title": lesson.title,
            "goal": lesson.goal,
            "exercise": lesson.exercise,
        }
        for lesson in TOUR_LESSONS
    ]


def render_index() -> str:
    """Render a numbered table of contents for the tour."""
    lines = [f"Tour of Whisper v{TOUR_VERSION} - {len(TOUR_LESSONS)} lessons"]
    for lesson in TOUR_LESSONS:
        lines.append(f"{lesson.number:>2}. {lesson.id} - {lesson.title}")
    return "\n".join(lines)


def render_lesson(ref: int | str, *, show_expected: bool = False) -> str:
    """Render one lesson as a readable tutorial page."""
    if not isinstance(show_expected, bool):
        raise TourError("show_expected must be a boolean")
    lesson = get_lesson(ref)
    lines = [
        f"Lesson {lesson.number}: {lesson.title}",
        "=" * (len(f"Lesson {lesson.number}: {lesson.title}")),
        f"Goal: {lesson.goal}",
        "",
        "Explanation:",
        lesson.explanation,
        "",
        "Code:",
        "```whisper",
        lesson.code.rstrip(),
        "```",
    ]
    if show_expected:
        lines.extend(["", "Expected output:", "```text", lesson.expected_output, "```"])
    lines.extend(["", f"Exercise: {lesson.exercise}", f"Hint: {lesson.hint}"])
    return "\n".join(lines)


def run_lesson(ref: int | str) -> dict[str, Any]:
    """Execute a lesson's real .wh program and compare stdout to expected output."""
    lesson = get_lesson(ref)
    base: dict[str, Any] = {
        "number": lesson.number,
        "id": lesson.id,
        "title": lesson.title,
        "ok": False,
        "output": "",
        "expected": lesson.expected_output,
        "error": None,
    }
    try:
        _, printed, _ = run_whisper_program(
            lesson.code,
            source_path=Path(f"tour_lesson_{lesson.number:02d}_{lesson.id}.wh"),
            call_main=True,
            capture_stdout=True,
        )
    except Exception as exc:  # pragma: no cover - lessons are verified in tests
        base["error"] = f"{type(exc).__name__}: {exc}"
        return base
    output = "\n".join(printed)
    base["output"] = output
    base["ok"] = normalize_output(output) == normalize_output(lesson.expected_output)
    if not base["ok"]:
        base["error"] = "output did not match expected"
    return base


def run_all(
    progress: Callable[[dict[str, Any], int, int], None] | None = None,
) -> dict[str, Any]:
    """Run every lesson; optional progress(result, index, total) callback after each."""
    if progress is not None and not callable(progress):
        raise TourError("progress must be callable or None")
    results: list[dict[str, Any]] = []
    total = len(TOUR_LESSONS)
    for index, lesson in enumerate(TOUR_LESSONS, start=1):
        result = run_lesson(lesson.number)
        results.append(result)
        if progress is not None:
            progress(result, index, total)
    passed = sum(1 for r in results if r["ok"])
    return {
        "version": TOUR_VERSION,
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "all_passed": passed == total,
        "results": results,
    }


def format_result(result: dict[str, Any]) -> str:
    """Format a single run_lesson result."""
    if not isinstance(result, dict) or "number" not in result or "ok" not in result:
        raise TourError("result must be a dict produced by run_lesson")
    head = f"Lesson {result['number']} ({result.get('id', '?')}): {'PASS' if result['ok'] else 'FAIL'}"
    lines = [head]
    if not result["ok"]:
        lines.append(f"  expected: {result.get('expected', '')!r}")
        lines.append(f"  got:      {result.get('output', '')!r}")
        if result.get("error"):
            lines.append(f"  error:    {result['error']}")
    return "\n".join(lines)


def validate_lessons() -> dict[str, Any]:
    """Validate structural integrity of the 15-lesson tour."""
    issues: list[str] = []
    if len(TOUR_LESSONS) != LESSON_COUNT:
        issues.append(f"expected {LESSON_COUNT} lessons, found {len(TOUR_LESSONS)}")
    numbers = [lesson.number for lesson in TOUR_LESSONS]
    if numbers != list(range(1, LESSON_COUNT + 1)):
        issues.append(f"lesson numbers must be 1..{LESSON_COUNT} in order: {numbers}")
    ids = [lesson.id for lesson in TOUR_LESSONS]
    if len(set(ids)) != len(ids):
        issues.append("duplicate lesson ids")
    for lesson in TOUR_LESSONS:
        for field in ("id", "title", "goal", "explanation", "code", "expected_output",
                      "exercise", "hint"):
            value = getattr(lesson, field)
            if not isinstance(value, str) or not value.strip():
                issues.append(f"lesson {lesson.number} has empty {field}")
        if "fn main(" not in lesson.code:
            issues.append(f"lesson {lesson.number} code lacks fn main()")
        if "```" in lesson.code or "```" in lesson.expected_output:
            issues.append(f"lesson {lesson.number} contains a markdown fence")
        if len(lesson.exercise) < 15 or len(lesson.hint) < 10:
            issues.append(f"lesson {lesson.number} exercise/hint too short")
    return {
        "ok": not issues,
        "issues": issues,
        "count": len(TOUR_LESSONS),
        "ids": ids,
        "version": TOUR_VERSION,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tour_lessons.py",
        description="Interactive 15-lesson Tour of Whisper Lang v2.0",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--list", action="store_true", help="list all lessons")
    group.add_argument("--show", metavar="LESSON", help="show a lesson by number or id")
    group.add_argument("--run", metavar="LESSON", help="run one lesson and check output")
    group.add_argument("--run-all", action="store_true", help="run every lesson")
    parser.add_argument("--json", action="store_true", help="emit JSON where supported")
    parser.add_argument("--no-expected", action="store_true",
                        help="hide expected output when using --show")
    return parser


def interactive(
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Run the text-based interactive tour until quit/EOF."""
    output_fn(render_index())
    output_fn("Type `help` for commands, or `quit` to leave.")
    while True:
        try:
            raw = input_fn("tour> ")
        except (EOFError, KeyboardInterrupt):
            output_fn("")
            output_fn("Tour ended.")
            return 0
        command = raw.strip()
        if not command:
            continue
        parts = command.split()
        name = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else None
        if name in ("quit", "exit", "q"):
            output_fn("Tour ended.")
            return 0
        if name in ("help", "?"):
            output_fn(
                "Commands: list | show <lesson> | run <lesson> | run-all | help | quit"
            )
        elif name == "list":
            output_fn(render_index())
        elif name == "show":
            if arg is None:
                output_fn("usage: show <lesson>")
                continue
            try:
                output_fn(render_lesson(arg))
            except TourError as exc:
                output_fn(f"error: {exc}")
        elif name == "run":
            if arg is None:
                output_fn("usage: run <lesson>")
                continue
            try:
                output_fn(format_result(run_lesson(arg)))
            except TourError as exc:
                output_fn(f"error: {exc}")
        elif name == "run-all":
            report = run_all()
            for result in report["results"]:
                output_fn(format_result(result))
            output_fn(f"Passed {report['passed']}/{report['total']}")
        else:
            output_fn(f"unknown command: {command} (try `help`)")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.list:
        if args.json:
            print(json.dumps({"version": TOUR_VERSION, "lessons": list_lessons()}, indent=2))
        else:
            print(render_index())
        return 0
    if args.show is not None:
        try:
            print(render_lesson(args.show, show_expected=not args.no_expected))
        except TourError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0
    if args.run is not None:
        try:
            result = run_lesson(args.run)
        except TourError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, indent=2) if args.json else format_result(result))
        return 0 if result["ok"] else 1
    if args.run_all:
        report = run_all()
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            for result in report["results"]:
                print(format_result(result))
            print(f"Passed {report['passed']}/{report['total']}")
        return 0 if report["all_passed"] else 1
    return interactive()


if __name__ == "__main__":
    raise SystemExit(main())
