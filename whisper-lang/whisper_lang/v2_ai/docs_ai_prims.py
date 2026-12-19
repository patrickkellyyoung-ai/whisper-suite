"""Verify the offline, executable examples in the AI Primitives guide."""
from __future__ import annotations

import doctest
import sys
from pathlib import Path

_PROJECT = Path(__file__).resolve().parents[2]
_GUIDE = _PROJECT / "docs" / "AI_PRIMITIVES.md"


def check_guide() -> doctest.TestResults:
    """Run the guide's pycon examples in order, as in one REPL session."""
    contents = _GUIDE.read_text(encoding="utf-8").splitlines(keepends=True)
    fenced = False
    examples = []
    for line in contents:
        if fenced and line.strip() == "```":
            fenced = False
            examples.append("\n")
        elif fenced:
            examples.append(line)
        elif line.strip() == "```pycon":
            fenced = True
        else:
            examples.append("\n")
    if fenced:
        raise ValueError(f"{_GUIDE}: unterminated pycon fenced block")
    example_source = "".join(examples)
    test = doctest.DocTestParser().get_doctest(example_source, {}, _GUIDE.stem, str(_GUIDE), 0)
    if not test.examples:
        raise ValueError(f"{_GUIDE}: no executable examples")
    return doctest.DocTestRunner(optionflags=doctest.ELLIPSIS).run(test)


def main() -> int:
    result = check_guide()
    print(f"{result.attempted - result.failed}/{result.attempted} AI guide examples passed")
    if result.failed:
        return 1
    print("WHISP2-035-R2 AI GUIDE PASSED")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(_PROJECT))
    raise SystemExit(main())
