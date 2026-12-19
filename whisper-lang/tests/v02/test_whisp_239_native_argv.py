"""WHISP-239: native ``.exe`` command-line runtime - argv, env, input, exit.

Acceptance: ``pytest tests/v02/test_whisp_239_native_argv.py`` verifies CLI args, stdin, env & exit codes on ``.exe``.

Every behaviour below is observed on a REAL executable: each Whisper program is compiled by ``build_native_exe`` (rustc)
and launched as a subprocess with real arguments, a real environment and real stdin; only the pure text-rewriting
tests run without a compiler.

Run:  python tests/v02/test_whisp_239_native_argv.py     (or pytest)
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen import native_cli_rt as rt  # noqa: E402
from whisper_lang.codegen.native_cli_rt import CliCallError, inject_runtime, translate_cli_calls  # noqa: E402
from whisper_lang.codegen.native_compiler import build_native_exe, compile_whisper_to_rust  # noqa: E402

PROGRAMS = {
    "args": '''fun main():
    let args = argv()
    let n = args.len()
    let c = argc()
    print("n={n} c={c}")
    for a in argv():
        print("[{a}]")
''',
    "argidx": '''fun main():
    let first = arg(0)
    let third = arg(2)
    let neg = arg(-1)
    let has0 = has_arg(0)
    let has5 = has_arg(5)
    let hasneg = has_arg(-1)
    print("first=[{first}] third=[{third}] neg=[{neg}] has0={has0} has5={has5} hasneg={hasneg}")
''',
    "env": '''fun main():
    let a = env("WH_T_SET")
    let b = env("WH_T_UNSET")
    let c = env("WH_T_UNSET", "fallback")
    let d = env("WH_T_SET", "ignored")
    let e1 = has_env("WH_T_SET")
    let e2 = has_env("WH_T_UNSET")
    let bad1 = env("")
    let bad2 = env("A=B")
    let bad3 = env("A=B", "dflt")
    let h = has_env("")
    print("a=[{a}] b=[{b}] c=[{c}] d=[{d}] e1={e1} e2={e2} bad1=[{bad1}] bad2=[{bad2}] bad3=[{bad3}] h={h}")
''',
    "prompt": '''fun main():
    let name = input("name? ")
    print("hello {name}")
''',
    "lines": '''fun main():
    let a = input()
    let b = input()
    let c = read_line()
    let e = at_eof()
    let d = input()
    let f = at_eof()
    print("a=[{a}] b=[{b}] c=[{c}] e={e} d=[{d}] f={f}")
''',
    "len": '''fun main():
    let s = input()
    let n = s.len()
    print("{n}")
''',
    "exit": '''fun main():
    print("before exit")
    let a = arg(0)
    if a == "zero":
        exit(0)
    if a == "one":
        exit(1)
    if a == "two":
        exit(2)
    if a == "answer":
        exit(42)
    if a == "max":
        exit(255)
    if a == "nested":
        for i in 0..5:
            print("i={i}")
            if i == 3:
                exit(7)
    print("after exit")
''',
    "exitfn": '''fun fail(code: i64):
    print("failing")
    exit(code)

fun main():
    fail(9)
    print("unreachable")
''',
    "plain": '''fun main():
    print("just output")
''',
    "panic": '''fun main():
    print("about to assert")
    assert 1 == 2
''',
    "greet": '''fun main():
    if argc() < 1:
        print("usage: greet NAME [--shout]")
        exit(2)
    let name = arg(0)
    let shout = has_arg(1)
    let greeting = env("GREETING", "Hello")
    if shout:
        print("{greeting}, {name}!!!")
    else:
        print("{greeting}, {name}.")
''',
    "shadow": '''fun exit(code: i64):
    print("custom exit {code}")

fun main():
    exit(5)
    print("still running")
''',
    "varnames": '''fun main():
    let env = 5
    let input = 6
    let argv = 7
    print("{env} {input} {argv}")
''',
}


@pytest.fixture(scope="module")
def build_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("whisp239")


@pytest.fixture(scope="module")
def exe(build_dir):
    cache = {}

    def get(name: str) -> Path:
        if name not in cache:
            src = build_dir / f"{name}.wh"
            src.write_text(PROGRAMS[name], encoding="utf-8")
            cache[name] = build_native_exe(src, build_dir / f"{name}.exe")
        return cache[name]

    return get


def run(path, args=(), stdin=b"", env=None, timeout=30):
    e = dict(os.environ)
    e.pop("WH_T_UNSET", None)
    e.update(env or {})
    p = subprocess.run([str(path), *args], input=stdin if isinstance(stdin, bytes) else stdin.encode("utf-8"),
                       capture_output=True, env=e, timeout=timeout)
    # no newline normalisation: Rust's println! emits "\n" only, and a stray "\r" must stay visible to the assertions
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


# ============================================================================== source rewriting (no compiler)
@pytest.mark.parametrize("src,want", [
    ("argv()", "wh_argv()"),
    ("argc()", "wh_argc()"),
    ("arg(0)", "wh_arg(0)"),
    ("arg(i + 1)", "wh_arg(i + 1)"),
    ("has_arg(2)", "wh_has_arg(2)"),
    ('env("HOME")', 'wh_env("HOME")'),
    ('env("HOME", "/tmp")', 'wh_env_or("HOME", "/tmp")'),
    ('has_env("X")', 'wh_has_env("X")'),
    ("input()", 'wh_input("")'),
    ('input("name? ")', 'wh_input("name? ")'),
    ("read_line()", "wh_read_line()"),
    ("at_eof()", "wh_stdin_eof()"),
    ("exit(3)", "wh_exit(3)"),
    ("exit( code )", "wh_exit(code)"),
    ('print(env("A", "b"))', 'print(wh_env_or("A", "b"))'),
    ('let x = input("a,b") + env("C")', 'let x = wh_input("a,b") + wh_env("C")'),
    ('env("A,B", arg(1))', 'wh_env_or("A,B", wh_arg(1))'.replace("wh_env_or", "wh_env_or")),
    ('env ( "X" )', 'wh_env("X")'),
    ("if argc() > 1 and has_arg(1):", "if wh_argc() > 1 and wh_has_arg(1):"),
    ("exit(env_code(1, 2))", "wh_exit(env_code(1, 2))"),
    ('exit(arg(0).len())', "wh_exit(wh_arg(0).len())"),
])
def test_calls_are_rewritten_to_runtime_functions(src, want):
    assert translate_cli_calls(src) == want


@pytest.mark.parametrize("src", [
    'print("exit(3) and env(X) and input()")',
    "let s = 'argv()'",
    'let t = "say \\"exit(1)\\" now"',
    "x.exit(1)",
    "obj.input()",
    "Foo::exit(2)",
    "my_exit(1)",
    "exits(1)",
    "exit_code",
    "let exit = 1",
    "let env = 5",
    "env",
    "input + 1",
    "argv",
    "inputs(3)",
    "a.env(\"X\")",
    "reexit(5)",
    "9exit(4)",
])
def test_non_calls_and_lookalikes_are_left_alone(src):
    assert translate_cli_calls(src) == src


def test_translation_is_idempotent_and_handles_nesting_and_unterminated_strings():
    once = translate_cli_calls('exit(arg(env("N", "1").len()))')
    assert once == 'wh_exit(wh_arg(wh_env_or("N", "1").len()))'
    assert translate_cli_calls(once) == once
    assert translate_cli_calls('env("unterminated') == 'env("unterminated'          # never raises, never loops
    assert translate_cli_calls('exit(') == "exit("
    assert translate_cli_calls("") == ""


@pytest.mark.parametrize("src", ["exit()", "exit(1, 2)", "argv(1)", "argc(2)", "arg()", "arg(1, 2)", "env()", 'env("a", "b", "c")',
                                 "has_arg()", "has_env()", "read_line(1)", "at_eof(1)", 'input("a", "b")'])
def test_wrong_argument_counts_are_compile_time_errors(src):
    with pytest.raises(CliCallError) as e:
        translate_cli_calls(src)
    assert src.split("(")[0] in str(e.value)


def test_user_defined_functions_with_cli_names_are_never_rewritten():
    assert translate_cli_calls("exit(5)", shadowed={"exit"}) == "exit(5)"
    assert translate_cli_calls('env("A") + exit(1)', shadowed={"exit"}) == 'wh_env("A") + exit(1)'
    assert rt.scan_user_functions(["fun exit(c: i64):\n    pass\npub fun input(x):\n    pass\nfn env():\n", "  fun arg(i):\n"]) == {"exit", "input", "env", "arg"}


def test_runtime_is_injected_only_when_used_and_only_once():
    plain = '// Generated\n#![allow(dead_code)]\n\nfn main() {\n    println!("hi");\n}\n'
    assert inject_runtime(plain) == plain                                   # byte-for-byte unchanged
    assert inject_runtime(plain.replace("hi", "wh_exit_not_a_call")) is not None
    used = plain.replace('println!("hi");', "wh_exit(3);")
    out = inject_runtime(used)
    assert out.count("Whisper CLI runtime (WHISP-239)") == 1 and inject_runtime(out) == out
    assert out.index("#![allow(dead_code)]") < out.index("pub fn wh_exit") < out.index("fn main()")   # after inner attributes
    commented = plain.replace('println!("hi");', "// wh_exit(3) is not called here")
    assert inject_runtime(commented) == commented
    assert not rt.uses_cli_runtime("fn main() { let wh_exits = 1; }")


def test_every_runtime_function_the_translator_can_emit_exists_in_the_runtime():
    emitted = {v[0] for v in rt.CLI_CALLS.values() if v[0]} | {"wh_env", "wh_env_or"}
    for fn in emitted:
        assert f"pub fn {fn}" in rt.RUNTIME_RUST, fn


# ============================================================================== real executables: argv
def test_no_arguments(exe):
    code, out, err = run(exe("args"))
    assert (code, out, err) == (0, "n=0 c=0\n", "")


def test_arguments_are_passed_exactly_including_spaces_unicode_quotes_and_empty(exe):
    args = ["alpha", "beta gamma", "日本語", "--flag=1", 'q"uote', "", "tab\tchar", "100%", "a&b", "C:\\dir\\file.txt"]
    code, out, err = run(exe("args"), args)
    assert code == 0 and err == ""
    lines = out.split("\n")
    assert lines[0] == f"n={len(args)} c={len(args)}"
    assert lines[1:1 + len(args)] == [f"[{a}]" for a in args]


def test_program_name_is_excluded_and_order_is_preserved(exe):
    args = [str(i) for i in range(50)]
    _, out, _ = run(exe("args"), args)
    assert out.split("\n")[1:51] == [f"[{i}]" for i in range(50)]
    assert out.startswith("n=50 c=50")


def test_arg_index_functions(exe):
    _, out, _ = run(exe("argidx"), ["one", "two", "three"])
    assert out == "first=[one] third=[three] neg=[] has0=true has5=false hasneg=false\n"
    _, out, _ = run(exe("argidx"), ["only"])
    assert out == "first=[only] third=[] neg=[] has0=true has5=false hasneg=false\n"
    _, out, _ = run(exe("argidx"))
    assert out == "first=[] third=[] neg=[] has0=false has5=false hasneg=false\n"


# ============================================================================== env
def test_env_set_unset_default_and_has_env(exe):
    _, out, err = run(exe("env"), env={"WH_T_SET": "value1"})
    assert err == ""
    assert out == ("a=[value1] b=[] c=[fallback] d=[value1] e1=true e2=false bad1=[] bad2=[] bad3=[dflt] h=false\n")


def test_env_value_is_unicode_empty_or_long(exe):
    _, out, _ = run(exe("env"), env={"WH_T_SET": "héllo 日本語 🙂"})
    assert out.startswith("a=[héllo 日本語 🙂] b=[]") and "e1=true" in out
    _, out, _ = run(exe("env"), env={"WH_T_SET": ""})
    assert out.startswith("a=[] b=[] c=[fallback] d=[]") and "e1=true" in out       # set-but-empty is still "set"
    _, out, _ = run(exe("env"), env={"WH_T_SET": "x" * 20000})
    assert out.startswith("a=[" + "x" * 20000 + "]")


def test_env_names_that_would_panic_in_rust_are_handled(exe):
    code, out, err = run(exe("env"), env={"WH_T_SET": "z"})
    assert code == 0 and "panicked" not in err and "bad1=[] bad2=[] bad3=[dflt] h=false" in out


def test_env_sees_the_real_process_environment_each_run(exe):
    outs = {run(exe("env"), env={"WH_T_SET": f"v{i}"})[1].split(" ")[0] for i in range(5)}
    assert outs == {f"a=[v{i}]" for i in range(5)}


# ============================================================================== input / stdin
def test_input_reads_a_line_and_prints_the_prompt(exe):
    code, out, _ = run(exe("prompt"), stdin="Ana\n")
    assert (code, out) == (0, "name? hello Ana\n")


def test_prompt_is_flushed_before_input_is_read(exe):
    """Interactive proof: the prompt must reach the pipe BEFORE we send any input (a missing flush would hang here)."""
    p = subprocess.Popen([str(exe("prompt"))], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    seen = bytearray()

    def reader():
        while True:
            b = os.read(p.stdout.fileno(), 1)
            if not b:
                return
            seen.extend(b)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    deadline = time.time() + 10
    while b"name? " not in bytes(seen) and time.time() < deadline:
        time.sleep(0.02)
    assert b"name? " in bytes(seen), f"prompt never appeared before input was supplied: {bytes(seen)!r}"
    assert p.poll() is None                       # still waiting for us
    p.stdin.write(b"Zed\n")
    p.stdin.flush()
    p.stdin.close()
    assert p.wait(timeout=15) == 0
    t.join(5)
    assert bytes(seen).replace(b"\r\n", b"\n") == b"name? hello Zed\n"


@pytest.mark.parametrize("stdin,expected", [
    ("Ana\n", "Ana"), ("Ana\r\n", "Ana"), ("Ana", "Ana"), ("\n", ""), ("\r\n", ""), ("  spaced  \n", "  spaced  "),
    ("日本語 🙂\n", "日本語 🙂"), ("a\r\r\n", "a\r"), ("tab\there\n", "tab\there"), ("first\nsecond\n", "first"),
])
def test_line_endings_and_content(exe, stdin, expected):
    _, out, _ = run(exe("prompt"), stdin=stdin)
    assert out == f"name? hello {expected}\n"


def test_empty_stdin_gives_empty_string_and_eof_flag(exe):
    code, out, _ = run(exe("lines"), stdin="")
    assert (code, out) == (0, "a=[] b=[] c=[] e=true d=[] f=true\n")


def test_multiple_lines_are_consumed_in_order_and_eof_is_distinguishable_from_an_empty_line(exe):
    code, out, _ = run(exe("lines"), stdin="one\n\nthree\nfour\n")
    assert out == "a=[one] b=[] c=[three] e=false d=[four] f=false\n"      # b is an EMPTY LINE: not eof
    _, out, _ = run(exe("lines"), stdin="one\ntwo\nthree\n")
    assert out == "a=[one] b=[two] c=[three] e=false d=[] f=true\n"        # d hit the real end of input
    _, out, _ = run(exe("lines"), stdin="x\r\ny\r\nz\r\nw")
    assert out == "a=[x] b=[y] c=[z] e=false d=[w] f=false\n"              # last line without a newline is data, not eof


def test_long_lines_are_read_whole(exe):
    for size in (1, 4095, 4096, 65536, 300_000):
        _, out, _ = run(exe("len"), stdin="y" * size + "\n")
        assert out == f"{size}\n"


def test_invalid_utf8_input_is_decoded_lossily_without_panicking(exe):
    code, out, err = run(exe("prompt"), stdin=b"caf\xe9 \xff\xfe end\n")
    assert code == 0 and "panicked" not in err
    assert out == "name? hello caf\ufffd \ufffd\ufffd end\n"


def test_closed_stdin_does_not_hang(exe):
    p = subprocess.Popen([str(exe("lines"))], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, _ = p.communicate(timeout=20)
    assert p.returncode == 0 and out.decode().replace("\r", "") == "a=[] b=[] c=[] e=true d=[] f=true\n"


# ============================================================================== exit codes
@pytest.mark.parametrize("arg,code,tail", [("zero", 0, ""), ("one", 1, ""), ("two", 2, ""), ("answer", 42, ""), ("max", 255, ""),
                                          ("nested", 7, "i=0\ni=1\ni=2\ni=3\n"), ("none", 0, "after exit\n")])
def test_exit_code_is_the_process_exit_status(exe, arg, code, tail):
    rc, out, err = run(exe("exit"), [arg])
    assert rc == code and err == ""
    assert out == "before exit\n" + tail


def test_output_is_flushed_before_exit_even_when_stdout_is_a_pipe(exe):
    for _ in range(5):
        rc, out, _ = run(exe("exit"), ["answer"])
        assert rc == 42 and out == "before exit\n"          # not lost in a buffer


def test_exit_from_a_helper_function_stops_the_program(exe):
    rc, out, _ = run(exe("exitfn"))
    assert rc == 9 and out == "failing\n"


def test_normal_end_is_zero_and_a_failed_assertion_is_101(exe):
    assert run(exe("plain")) == (0, "just output\n", "")
    rc, out, err = run(exe("panic"))
    assert rc == 101 and out == "about to assert\n" and "panicked" in err


def test_exit_code_survives_a_parent_that_checks_it_repeatedly(exe):
    codes = [run(exe("exit"), [a])[0] for a in ("one", "two", "answer", "zero", "max", "none")]
    assert codes == [1, 2, 42, 0, 255, 0]


# ============================================================================== whole programs
def test_greeter_cli_end_to_end(exe):
    assert run(exe("greet"), ["Ana"]) == (0, "Hello, Ana.\n", "")
    assert run(exe("greet"), ["Ana", "--shout"]) == (0, "Hello, Ana!!!\n", "")
    assert run(exe("greet"), ["Ana"], env={"GREETING": "Hola"}) == (0, "Hola, Ana.\n", "")
    rc, out, _ = run(exe("greet"))
    assert (rc, out) == (2, "usage: greet NAME [--shout]\n")


def test_user_defined_function_named_exit_shadows_the_builtin(build_dir, exe):
    rc, out, _ = run(exe("shadow"))
    assert (rc, out) == (0, "custom exit 5\nstill running\n")       # the user's exit ran; the process was NOT ended
    src = compile_whisper_to_rust(build_dir / "shadow.wh")
    assert "wh_exit(5)" not in src and "Whisper CLI runtime" not in src


def test_local_variables_named_like_the_builtins_are_unaffected(exe):
    assert run(exe("varnames")) == (0, "5 6 7\n", "")


def test_programs_that_do_not_use_the_runtime_are_unchanged(build_dir):
    p = build_dir / "plain.wh"
    p.write_text(PROGRAMS["plain"], encoding="utf-8")
    src = compile_whisper_to_rust(p)
    assert "Whisper CLI runtime" not in src and "wh_" not in src


def test_used_runtime_is_inserted_after_the_crate_attributes(build_dir):
    p = build_dir / "greet.wh"
    p.write_text(PROGRAMS["greet"], encoding="utf-8")
    src = compile_whisper_to_rust(p)
    assert src.index("#![allow(") < src.index("Whisper CLI runtime (WHISP-239)") < src.index("fn main()")


def test_wrong_cli_call_arity_fails_at_whisper_compile_time(build_dir):
    p = build_dir / "bad.wh"
    p.write_text("fun main():\n    exit()\n", encoding="utf-8")
    with pytest.raises(CliCallError) as e:
        compile_whisper_to_rust(p)
    assert "exit() takes 1 argument" in str(e.value)


def test_self_demo_prints_pass_token(capsys):
    assert rt.main([]) == 0
    assert rt.PASS_TOKEN in capsys.readouterr().out


def main() -> int:
    rc = int(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
    if rc == 0:
        print("WHISP-239 PASS: native exe CLI runtime - argv, env, stdin input and exit codes verified on real executables (pytest suite green)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
