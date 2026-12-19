"""WHISP2-085-R2: isolated Stage-1/Stage-2 compiler integration gate.

The smoke imports the stage-1 compiler, executes the emitted Stage-2 artifact
in a clean namespace, checks output parity over representative programs and
negative inputs, and records a content digest for the exact artifact tested.
The generated compiler must be self-contained: importing the stage-1 module
from whc2 would make a parity check meaningless and is rejected here.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.selfhost.bootstrap_stage2 import (  # noqa: E402
    BootError,
    WHC_WH,
    compile_program as compile_stage1,
    stage2_compiler_source,
)

PASS_TOKEN = "WHISP2_085_R2_OK"


class Pillar2SmokeError(RuntimeError):
    """A mismatch or broken invariant in the two-stage compiler pass."""


def run_pillar2_smoke() -> dict:
    """Execute parity and failure-path checks against an isolated whc2."""
    artifact = stage2_compiler_source()
    forbidden = ("importlib", "bootstrap_stage2", "from whisper_lang.selfhost")
    if any(fragment in artifact for fragment in forbidden):
        raise Pillar2SmokeError("whc2 imports stage-1 code instead of standing alone")
    namespace: dict = {"__name__": "whc2_isolated"}
    exec(compile(artifact, "<whc2-stage2>", "exec"), namespace)  # noqa: S102 - audited generated compiler
    stage2 = namespace.get("compile_program")
    stage2_error = namespace.get("Stage2Error")
    if not callable(stage2) or not isinstance(stage2_error, type):
        raise Pillar2SmokeError("stage-2 artifact is missing its compiler or diagnostic type")

    programs = [
        WHC_WH,
        "let a = 8\nlet b = 7\nlet c = a - b\nprint(c)\n",
        "# comment and blank lines\nlet left = -12\nlet right = 4\nlet product = left * right\nprint(product)\n",
        "let first = 5\nlet second = first + first\nprint(second)\n",
    ]
    outputs = []
    for index, source in enumerate(programs):
        expected = compile_stage1(source)
        actual = stage2(source)
        if actual != expected:
            raise Pillar2SmokeError(f"stage-2 parity mismatch in fixture {index}")
        outputs.append(actual)

    invalid = ["", "  \n# comment only\n", "print(missing)\n", "let x = 1\njump x\n"]
    rejected = 0
    for source in invalid:
        try:
            compile_stage1(source)
        except BootError as first_error:
            try:
                stage2(source)
            except stage2_error as second_error:
                if str(first_error) != str(second_error):
                    raise Pillar2SmokeError(
                        f"diagnostic mismatch: stage1={first_error}, stage2={second_error}")
                rejected += 1
            else:
                raise Pillar2SmokeError("stage-2 accepted invalid source rejected by stage-1")
        else:
            raise Pillar2SmokeError("invalid fixture unexpectedly passed stage-1")

    digest = hashlib.sha256(artifact.encode("utf-8")).hexdigest()
    return {"passed": len(outputs) == len(programs) and rejected == len(invalid),
            "stage1_stage2_fixtures": len(outputs), "matched_invalid_diagnostics": rejected,
            "stage2_sha256": digest, "compiler_output_lines": sum(x.count("\n") for x in outputs),
            "sample_output": outputs[0]}


def main() -> int:
    report = run_pillar2_smoke()
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        print("WHISP2_085_R2_FAILED")
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
