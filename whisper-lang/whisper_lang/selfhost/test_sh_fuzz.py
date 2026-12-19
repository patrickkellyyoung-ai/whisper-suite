"""Deterministic 500-program differential fuzz test for generated Stage-2 whc."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.selfhost.bootstrap_stage2 import BootError, compile_program as stage1_compile, stage2_compiler_source

PASS_TOKEN = "WHISP2_078_STAGE2_FUZZ_PASS"
OPERATORS = ("+", "-", "*")


def _stage2_compiler():
    namespace: dict[str, object] = {}
    exec(compile(stage2_compiler_source(), "<whc2-fuzz>", "exec"), namespace)
    return namespace["compile_program"], namespace["Stage2Error"]


def generate_program(seed: int, index: int) -> tuple[str, str]:
    rng = random.Random((seed << 16) ^ index)
    env: dict[str, int] = {}
    source_lines = [f"# generated case {index}"]
    expected_lines: list[str] = []
    count = rng.randint(2, 12)
    for slot in range(count):
        name = f"v{slot}"
        if not env or rng.random() < 0.45:
            value = rng.randint(-100_000, 100_000)
            source_lines.append(f"let {name} = {value}")
            env[name] = value
            expected_lines.append(f"const {name} {value}")
        else:
            left, right = rng.sample(list(env), 2) if len(env) > 1 else (next(iter(env)), next(iter(env)))
            op = rng.choice(OPERATORS)
            a, b = env[left], env[right]
            value = a + b if op == "+" else a - b if op == "-" else a * b
            source_lines.append(f"let {name} = {left} {op} {right}")
            env[name] = value
            expected_lines.append(f"fold {name} {value}")
    printed = f"v{count - 1}"
    source_lines.append(f"print({printed})")
    expected_lines.append(f"emit {printed} {env[printed]}")
    return "\n".join(source_lines) + "\n", "\n".join(expected_lines) + "\n"


def run_fuzz(cases: int = 500, seed: int = 46078) -> dict[str, object]:
    if cases < 1 or cases > 10_000:
        raise ValueError("cases must be in [1, 10000]")
    stage2, stage2_error = _stage2_compiler()
    digest = hashlib.sha256()
    for index in range(cases):
        source, expected = generate_program(seed, index)
        output1 = stage1_compile(source)
        output2 = stage2(source)
        if output1 != output2 or output1 != expected:
            raise AssertionError(f"case {index} mismatch\nexpected={expected!r}\nstage1={output1!r}\nstage2={output2!r}\nsource={source}")
        digest.update(source.encode("utf-8"))
        digest.update(output2.encode("utf-8"))
    malformed = ["", "# no statements\n", "print(unknown)\n", "let a = 1\njump a\n"]
    for source in malformed:
        for compiler, error_type in ((stage1_compile, BootError), (stage2, stage2_error)):
            try:
                compiler(source)
            except (error_type, ValueError):
                continue
            raise AssertionError(f"invalid source accepted by compiler: {source!r}")
    return {"cases": cases, "seed": seed, "malformed_cases": len(malformed),
            "stage1_stage2_oracle_match": True, "sha256": digest.hexdigest()}


def _self_test() -> None:
    report = run_fuzz()
    assert report["cases"] == 500 and report["stage1_stage2_oracle_match"]
    for cases in (0, 10_001):
        try:
            run_fuzz(cases)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid case count accepted: {cases}")
    print(PASS_TOKEN, json.dumps(report, sort_keys=True))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=500)
    parser.add_argument("--seed", type=int, default=46078)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--token", default=PASS_TOKEN)
    args = parser.parse_args(argv)
    report = run_fuzz(args.cases, args.seed)
    print("STAGE2_FUZZ_RESULT", json.dumps(report, sort_keys=True))
    print(args.token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
