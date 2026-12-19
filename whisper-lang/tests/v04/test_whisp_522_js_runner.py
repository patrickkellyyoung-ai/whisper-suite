"""Actual Node execution, compiled Whisper output, errors and resource supervision."""
import json
import shutil

import pytest

from whisper_lang.codegen.js_runner import JSRunnerError, run_file, run_source


def test_real_node_esm_await_and_utf8_diagnostics():
    result = run_source('const n = await Promise.resolve(7); console.log(JSON.stringify({n, label:"\\u03bb"})); console.error("diagnostic");')
    assert result.require_success().runtime == "node"
    assert json.loads(result.stdout) == {"n": 7, "label": "\u03bb"}
    assert result.stderr.strip() == "diagnostic"
    assert result.duration_s > 0


def test_actual_file_relative_imports_arguments_and_commonjs_file_io(tmp_path):
    (tmp_path / "helper.mjs").write_text("export const amount = 6;", encoding="utf-8")
    script = tmp_path / "app.mjs"
    script.write_text('import {amount} from "./helper.mjs"; console.log(amount + Number(process.argv[2]));',
                      encoding="utf-8")
    assert run_file(script, args=["4"]).require_success().stdout.strip() == "10"
    (tmp_path / "data.json").write_text('{"actual":11}', encoding="utf-8")
    result = run_source('const fs=require("node:fs"); console.log(JSON.parse(fs.readFileSync("data.json","utf8")).actual);',
                        module="commonjs", cwd=tmp_path)
    assert result.require_success().stdout.strip() == "11"


def test_real_whisper_compilation_and_node_match_vm_result():
    from whisper_lang.codegen.js_compiler import compile_source
    from whisper_lang.frontend.parser import parse_program
    from whisper_lang.vm.interpreter import WhisperInterpreter

    source = '''
fn double(x):
    return x * 2
fn main():
    let answer = double(21)
    print(answer)
    return answer
'''
    actual_vm = WhisperInterpreter(parse_program(source)).call("main", [])
    actual_js = run_source(compile_source(source)).require_success()
    assert actual_vm == 42 and actual_js.stdout.strip() == str(actual_vm)


def test_nonzero_exit_and_syntax_errors_preserve_real_diagnostics():
    result = run_source('console.log("before"); throw new Error("actual boom");')
    assert not result.ok and result.returncode != 0
    assert result.stdout.strip() == "before" and "actual boom" in result.stderr
    with pytest.raises(JSRunnerError) as caught:
        result.require_success()
    assert caught.value.code == "NONZERO_EXIT" and b"actual boom" in caught.value.stderr_bytes
    syntax = run_source("const = ;")
    assert not syntax.ok and "SyntaxError" in syntax.stderr


def test_timeout_output_limit_and_invalid_utf8_are_explicit():
    with pytest.raises(JSRunnerError) as caught:
        run_source('console.log("started"); setInterval(()=>{},1000);', timeout_s=0.8)
    assert caught.value.code == "TIMEOUT" and b"started" in caught.value.stdout_bytes
    with pytest.raises(JSRunnerError) as caught:
        run_source('process.stdout.write("x".repeat(200000));', max_output_bytes=4096)
    assert caught.value.code == "OUTPUT_LIMIT"
    assert len(caught.value.stdout_bytes) + len(caught.value.stderr_bytes) <= 4096
    with pytest.raises(JSRunnerError) as caught:
        run_source("process.stdout.write(Buffer.from([255]));")
    assert caught.value.code == "INVALID_OUTPUT" and caught.value.stdout_bytes == b"\xff"


def test_invalid_inputs_and_missing_optional_runtime_are_not_success(tmp_path):
    script = tmp_path / "valid.js"
    script.write_text("console.log(1);", encoding="utf-8")
    for options in ({"runtime": "unknown"}, {"timeout_s": float("nan")}, {"timeout_s": True},
                    {"max_output_bytes": 0}, {"args": "accidental-string"}, {"cwd": tmp_path / "absent"}):
        with pytest.raises(JSRunnerError):
            run_file(script, **options)
    with pytest.raises(JSRunnerError):
        run_file(tmp_path / "missing.js")
    with pytest.raises(JSRunnerError):
        run_source("")
    if shutil.which("bun") is None:
        with pytest.raises(JSRunnerError) as caught:
            run_source("console.log(1);", runtime="bun")
        assert caught.value.code == "RUNTIME_NOT_FOUND"
    else:
        assert run_source("console.log(1);", runtime="bun").require_success().stdout.strip() == "1"


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_522_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
