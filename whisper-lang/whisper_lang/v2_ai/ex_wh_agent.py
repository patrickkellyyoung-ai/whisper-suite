"""Launch the bounded, text-only multi-persona example written in Whisper."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.unified_parser import AgentDecl, parse_module
from whisper_lang.vm.full_runtime import WhisperRuntimeError, run_whisper_program

_PROGRAM = Path(__file__).with_name("multi_persona.wh")


def run_review(model: str, text: str, *, path: Path = _PROGRAM) -> dict[str, object]:
    if not model.strip() or not text.strip():
        raise ValueError("Both model and source text are required")
    source = path.read_text(encoding="utf-8")
    roles: dict[str, str] = {}
    regions = []
    for item in parse_module(source).items:
        if not isinstance(item, AgentDecl):
            continue
        spec = item.spec
        if spec.tools or spec.memory is not None:
            raise ValueError("The text-only review example permits no tool bindings or persistent memory")
        if spec.name in roles:
            raise ValueError(f"Duplicate review persona {spec.name!r}")
        roles[spec.name] = spec.persona
        regions.append(item.span)
    if set(roles) != {"Editor", "Reviewer", "Synthesizer"}:
        raise ValueError("Expected the Editor, Reviewer, and Synthesizer personas")

    # The full VM runs the host code; the canonical parser supplies persona metadata.
    for span in reversed(regions):
        source = source[:span.start] + "\n" * source[span.start:span.end].count("\n") + source[span.end:]
    value, _, _ = run_whisper_program(source, source_path=path, extra_env={
        "reviewer_roles": [(name, roles[name]) for name in ("Editor", "Reviewer")],
        "synthesizer": roles["Synthesizer"], "model": model, "user_text": text,
    })
    if not isinstance(value, list) or len(value) != 2 or not isinstance(value[1], str):
        raise RuntimeError("Whisper review did not return feedback and a summary")
    reviews, summary = value
    return {"reviews": reviews, "summary": summary}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("text", nargs="?")
    if argv is None and len(sys.argv) == 1:
        import pytest

        tests = Path(__file__).with_name("test_whisp2_023_ex_wh_agent.py")
        result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
        if result == pytest.ExitCode.OK:
            print("WHISP2-023-R2 MULTI-PERSONA WHISPER PASSED")
        return int(result)
    args = parser.parse_args(argv)
    if not args.model or args.text is None:
        parser.error("--model and source text are required")
    try:
        result = run_review(args.model, args.text)
    except (OSError, ValueError, SyntaxError, WhisperRuntimeError) as exc:
        parser.exit(1, f"Whisper review failed: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
