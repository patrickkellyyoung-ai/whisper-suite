"""Tests for the natural-language script builder (WHISP-391)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.ai_create import (  # noqa: E402
    INTENTS,
    PASS_TOKEN,
    GeneratedScript,
    IntentMatch,
    ScriptBuilder,
    classify,
    generate,
    main,
    validate_code,
)

ALWAYS_OK = lambda code: (True, "OK")  # noqa: E731


def _fast_builder(provider=None):
    return ScriptBuilder(provider, validator=ALWAYS_OK)


# ------------------------------------------------------------------ intent
@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("say hello to the world", "greeting"),
        ("make a countdown from 10", "countdown"),
        ("write fizzbuzz up to 30", "fizzbuzz"),
        ("compute the factorial of 6", "factorial"),
        ("print the fibonacci sequence", "fibonacci"),
        ("sum the numbers from 1 to 100", "sum"),
        ("build a multiplication table of 7", "table"),
        ("list primes below 50", "primes"),
        ("convert 100 celsius to fahrenheit", "temperature"),
        ("do a little dance", "script"),
    ],
)
def test_classify_routes_to_intent(prompt, expected):
    assert classify(prompt).kind == expected


def test_classify_is_case_insensitive():
    assert classify("HELLO THERE").kind == "greeting"


def test_classify_returns_intent_match_with_confidence():
    match = classify("please write fizzbuzz and a countdown")
    assert isinstance(match, IntentMatch)
    assert 0.0 < match.confidence <= 1.0


def test_classify_rejects_non_text():
    with pytest.raises(TypeError):
        classify(42)  # type: ignore[arg-type]


def test_fallback_intent_has_low_confidence():
    assert classify("something entirely unrelated").confidence <= 0.1


# ------------------------------------------------------------------ generation
def test_build_returns_generated_script():
    script = _fast_builder().build("make a countdown from 4")
    assert isinstance(script, GeneratedScript)
    assert script.intent == "countdown"
    assert script.title
    assert script.source == "template"
    assert script.lines > 1
    assert "countdown" in script.summary()


def test_countdown_uses_requested_number():
    script = _fast_builder().build("countdown from 7 please")
    assert "var n = 7" in script.code


def test_countdown_clamps_absurd_numbers():
    script = _fast_builder().build("countdown from 999999")
    assert "var n = 100" in script.code


def test_greeting_uses_quoted_name():
    script = _fast_builder().build('say hello to "Ada"')
    assert 'let who = "Ada"' in script.code
    assert '"Hello, " + who' in script.code


def test_greeting_defaults_without_a_name():
    script = _fast_builder().build("hello there")
    assert "Hello, world!" in script.code


def test_fizzbuzz_limit_is_parameterised():
    script = _fast_builder().build("fizzbuzz up to 9")
    assert "1..10" in script.code


def test_temperature_conversion_uses_value():
    script = _fast_builder().build("convert 100 celsius")
    assert "100.0" in script.code


def test_empty_prompt_rejected():
    with pytest.raises(ValueError):
        _fast_builder().build("   ")


def test_non_text_prompt_rejected():
    with pytest.raises(TypeError):
        _fast_builder().build(None)  # type: ignore[arg-type]


def test_generate_helper():
    script = generate("hello", validator=ALWAYS_OK)
    assert script.intent == "greeting"


# ------------------------------------------------------------------ real CLI gate
@pytest.mark.parametrize("kind", sorted(INTENTS))
def test_every_template_passes_whisper_check(kind):
    code = INTENTS[kind][1]("sample request with 6 items")
    ok, output = validate_code(code)
    assert ok is True, f"{kind}: {output}"


@pytest.mark.parametrize("prompt", ["make a countdown from 3", "sum 1 to 10",
                                    "convert 21 celsius"])
def test_generated_programs_actually_run(prompt):
    script = ScriptBuilder().build(prompt)
    with tempfile.TemporaryDirectory() as workspace:
        path = Path(workspace) / "app.wh"
        path.write_text(script.code, encoding="utf-8")
        completed = subprocess.run(
            [sys.executable, "-m", "whisper_lang.cli.main", "run", str(path)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip()


def test_build_rejects_code_that_fails_validation():
    builder = ScriptBuilder(validator=lambda code: (False, "boom"))
    with pytest.raises(RuntimeError, match="boom"):
        builder.build("hello")


def test_validate_code_rejects_empty_program():
    ok, output = validate_code("   \n")
    assert ok is False
    assert "empty" in output


def test_validate_code_reports_syntax_errors():
    # ``whisper check`` recovers from some malformed headers, so use input the
    # lexer cannot represent at all.
    ok, output = validate_code("let = = =\n")
    assert ok is False
    assert "syntax error" in output


# ------------------------------------------------------------------ provider
def test_provider_code_is_used_when_valid():
    builder = ScriptBuilder(lambda prompt: "fn main():\n    print(1)\n",
                            validator=ALWAYS_OK)
    script = builder.build("anything at all")
    assert script.source == "provider"
    assert "print(1)" in script.code


def test_provider_code_is_rejected_when_invalid():
    def validator(code):
        bad = "garbage" in code
        return (not bad, "syntax error" if bad else "OK")

    builder = ScriptBuilder(lambda prompt: "total garbage\n", validator=validator)
    script = builder.build("make a greeting")
    assert script.source == "template"
    assert "rejected" in script.notes


def test_provider_failure_falls_back_to_template():
    def broken(prompt):
        raise RuntimeError("model offline")

    script = ScriptBuilder(broken, validator=ALWAYS_OK).build("hello")
    assert script.source == "template"
    assert "offline" in script.notes


def test_provider_fenced_code_block_is_unwrapped():
    provider = lambda prompt: "Here you go:\n```whisper\nfn main():\n    print(7)\n```\n"

    def validator(code):
        return (code.startswith("fn main():"), "bad" if not code.startswith("fn main():") else "OK")

    script = ScriptBuilder(provider, validator=validator).build("anything")
    assert script.source == "provider"
    assert "```" not in script.code


def test_provider_can_be_skipped():
    calls = {"n": 0}

    def provider(prompt):
        calls["n"] += 1
        return "fn main():\n"

    builder = ScriptBuilder(provider, validator=ALWAYS_OK)
    builder.build("hello", use_provider=False)
    assert calls["n"] == 0


# ------------------------------------------------------------------ writing
def test_write_creates_file(tmp_path):
    target = tmp_path / "nested" / "app.wh"
    written = _fast_builder().write("make a countdown from 2", target)
    assert written == target
    assert "var n = 2" in target.read_text(encoding="utf-8")


def test_write_refuses_overwrite_without_force(tmp_path):
    target = tmp_path / "app.wh"
    target.write_text("original\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _fast_builder().write("hello", target)
    assert target.read_text(encoding="utf-8") == "original\n"


def test_write_force_overwrites(tmp_path):
    target = tmp_path / "app.wh"
    target.write_text("original\n", encoding="utf-8")
    _fast_builder().write("hello", target, force=True)
    assert "Hello" in target.read_text(encoding="utf-8")


# ------------------------------------------------------------------ CLI
def test_cli_writes_requested_file(tmp_path):
    target = tmp_path / "demo.wh"
    code = main(['make a countdown from 3', "-o", str(target)])
    assert code == 0
    text = target.read_text(encoding="utf-8")
    assert "var n = 3" in text
    assert "Liftoff" in text


def test_cli_stdout_prints_program(capsys):
    code = main(["say hello", "--stdout"])
    assert code == 0
    out = capsys.readouterr().out
    assert "fn main():" in out


def test_cli_without_request_returns_usage_error(capsys):
    assert main([]) == 2
    assert "no request" in capsys.readouterr().err


def test_cli_missing_output_path_returns_error(capsys):
    assert main(["hello", "-o"]) == 2
    assert "-o needs a path" in capsys.readouterr().err


def test_cli_refuses_existing_file_without_force(tmp_path, capsys):
    target = tmp_path / "exists.wh"
    target.write_text("keep me\n", encoding="utf-8")
    assert main(["say hello", "-o", str(target)]) == 1
    assert "refusing to overwrite" in capsys.readouterr().err
    assert target.read_text(encoding="utf-8") == "keep me\n"


def test_cli_force_flag_overwrites(tmp_path):
    target = tmp_path / "exists.wh"
    target.write_text("keep me\n", encoding="utf-8")
    assert main(["say hello", "-o", str(target), "--force"]) == 0
    assert "Hello" in target.read_text(encoding="utf-8")


def test_cli_help_prints_usage(capsys):
    assert main(["--help"]) == 0
    assert "usage: whisper create" in capsys.readouterr().out


def test_cli_module_entry_point(tmp_path):
    target = tmp_path / "mod.wh"
    completed = subprocess.run(
        [sys.executable, "-m", "whisper_lang.tools.ai_create",
         "list primes below 10", "-o", str(target)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stderr
    assert target.exists()
    assert "is_prime" in target.read_text(encoding="utf-8")
    assert PASS_TOKEN not in completed.stdout  # CLI reports the file, not the token
