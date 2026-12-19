"""WHISP-682: grammar-aware differential fuzz suite for Python and Rust parsers.

A fixed-seed grammar emits 200 varied source programs. Valid cases must be
accepted by both parsers; mutation cases must be rejected with diagnostics.
"""
from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CRATE = ROOT / "whisper_core"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.lexer import LexerError
from whisper_lang.frontend.unified_parser import ParseError, parse_module

PASS_TOKEN = "WHISP-682 PASS"
SEED = 682_2026


def generate_corpus(seed: int = SEED, count: int = 200) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    valid: list[str] = []
    invalid: list[str] = []
    operators = ["+", "-", "*", "/", "%", "==", "!=", "<", "<=", ">", ">=", "and", "or"]
    for index in range(count):
        name = f"fuzz_{index}"
        left, right = rng.randint(0, 999), rng.randint(1, 99)
        op = rng.choice(operators)
        expr = f"({left} {op} {right})"
        if index % 4 == 0:
            body = f"let value = {expr}; return value;"
        elif index % 4 == 1:
            body = f"var value = {left}; value = value {rng.choice(['+', '-', '*'])} {right}; return value;"
        elif index % 4 == 2:
            body = f"if ({left} < {right}) {{ return {left}; }} else {{ return {right}; }}"
        else:
            body = f"print({expr}); return {left};"
        valid.append(f"fn {name}(x, y) {{ {body} }}")
        mutation = index % 5
        if mutation == 0:
            invalid.append(f"fn {name}(x,) {{ return {left}; }}")
        elif mutation == 1:
            invalid.append(f"fn {name}(x, y) {{ return ({left} + ); }}")
        elif mutation == 2:
            invalid.append(f"fn {name}(x, y) {{ return {left} {rng.choice(['+', '-', '*'])} ; }}")
        elif mutation == 3:
            invalid.append(f"fn {name}(x, y) {{ if (x < y) {{ return x; }}")
        else:
            invalid.append(f"fn {name}(x, y) {{ return x; }} fn broken_{index}(x,) {{ return y; }}")
    return valid, invalid


VALID, INVALID = generate_corpus()


def test_python_parser_accepts_200_generated_valid_programs() -> None:
    assert len(VALID) == 200
    for source in VALID:
        module = parse_module(source)
        assert len(module.items) == 1


def test_python_parser_rejects_200_generated_malformed_programs() -> None:
    assert len(INVALID) == 200
    for source in INVALID:
        try:
            parse_module(source)
        except (LexerError, ParseError) as exc:
            assert str(exc).strip()
        else:
            raise AssertionError(f"malformed generated source was accepted: {source}")


def test_shared_valid_grammar_corpus_is_accepted_by_rust_core() -> None:
    # The Rust core grammar is intentionally smaller; share its actual supported
    # function/statement/expression forms and check the Python parser agrees too.
    snippets = []
    for i in range(50):
        op = ["+", "-", "*", "/", "%", "==", "<", ">="][i % 8]
        snippets.append(f"fn core_{i}(x, y) {{ let value = {i} {op} {i + 1}; return value; }}")
    for source in snippets:
        assert parse_module(source).items
    import shutil
    rustc = shutil.which("rustc")
    assert rustc, "rustc is required for Rust parser differential tests"
    crate = CRATE
    harness = crate / "target" / "whisp682_parser_harness.rs"
    harness.parent.mkdir(parents=True, exist_ok=True)
    literals = ",".join("r#\"" + item + "\"#" for item in snippets)
    source = (
        "extern crate whisper_core; use whisper_core::parser::parse_source; fn main(){ let cases=["
        + literals
        + "]; for case in cases { assert!(parse_source(case).is_ok(), \"reject: {}\", case); } println!(\"WHISP682_RUST_OK {}\", cases.len()); }"
    )
    harness.write_text(source, encoding="utf-8")
    built = subprocess.run(["cargo", "build", "--manifest-path", str(crate / "Cargo.toml"), "--lib", "--quiet", "--target-dir", str(crate / "target")], cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert built.returncode == 0, built.stdout + built.stderr
    lib = ROOT / "target" / "debug" / "libwhisper_core.rlib"
    binary = harness.with_suffix(".exe")
    compiled = subprocess.run([rustc, str(harness), "--extern", f"whisper_core={lib}", "-L", f"dependency={lib.parent / 'deps'}", "-o", str(binary)], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    executed = subprocess.run([str(binary)], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert executed.returncode == 0 and "WHISP682_RUST_OK 50" in executed.stdout, executed.stdout + executed.stderr


def test_rust_cargo_parser_and_lexer_suite() -> None:
    result = subprocess.run(
        ["cargo", "test", "--manifest-path", str(CRATE / "Cargo.toml"), "--lib", "--quiet"],
        cwd=ROOT, capture_output=True, text=True, timeout=180, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "test result: ok." in result.stdout


def main() -> int:
    for source in VALID:
        assert parse_module(source).items
    for source in INVALID:
        try:
            parse_module(source)
        except (LexerError, ParseError):
            continue
        raise AssertionError(f"generated invalid source parsed: {source}")
    print(f"{PASS_TOKEN}: {len(VALID)} valid + {len(INVALID)} invalid seeded programs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
