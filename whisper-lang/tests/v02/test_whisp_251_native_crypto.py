"""WHISP-251: SHA-256 inside native `.exe` binaries matches NIST vectors (and CPython's hashlib, and the VM).

Every check that matters runs a REAL compiled executable: Whisper source -> generated Rust -> ``rustc`` -> ``.exe``
-> stdout, compared with NIST FIPS 180-4 vectors, with ``hashlib`` over every block-boundary length, and byte for
byte with the interpreter running the same program.

Pass token: ``WHISP-251 PASS`` (printed when run directly).
"""
import contextlib
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_compiler import build_native_exe, compile_whisper_to_rust  # noqa: E402
from whisper_lang.vm.full_runtime import run_whisper_program  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("rustc") is None, reason="needs rustc to build native executables")

# FIPS 180-4 / NIST example messages and digests
NIST = [
    ("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    ("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
    ("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
     "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"),
    ("abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
     "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"),
    ("a" * 1_000_000, "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"),
    ("The quick brown fox jumps over the lazy dog", "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592"),
    ("The quick brown fox jumps over the lazy dog.", "ef537f25c895bfa782526529a9b63d97aa631564d5d789c2b765448c8635fb6c"),
]


def wh_lit(text: str) -> str:
    """A Whisper/Rust-compatible string literal for ``text``."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r") + '"'


@pytest.fixture(scope="module")
def work():
    d = Path(tempfile.mkdtemp(prefix="whisp251_"))
    yield d
    shutil.rmtree(d, ignore_errors=True)


def build_and_run(work, name, source, env=None):
    src = work / f"{name}.wh"
    src.write_text(source, encoding="utf-8")
    exe = build_native_exe(src, work / f"{name}.exe")
    full_env = dict(os.environ)
    full_env.update(env or {})
    r = subprocess.run([str(exe)], capture_output=True, env=full_env, timeout=60)
    assert r.returncode == 0, r.stderr.decode(errors="replace")
    return r.stdout.decode("utf-8")


def vm_run(source):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_whisper_program(source)
    return buf.getvalue().replace("\r\n", "\n")


# ====================================================================== the acceptance criterion
def test_compiled_exe_matches_nist_sha256_vectors(work):
    prog = "import crypto\n\nfun main():\n" + "".join(f"    print(crypto.sha256_hex({wh_lit(m)}))\n" for m, _ in NIST)
    out = build_and_run(work, "nist", prog).split("\n")
    assert out[:len(NIST)] == [d for _, d in NIST]
    for (m, d) in NIST:  # the expected values themselves are right (cross-checked against hashlib)
        assert hashlib.sha256(m.encode()).hexdigest() == d


def test_every_length_around_every_block_boundary_matches_hashlib(work):
    lengths = sorted(set(list(range(0, 200)) + [255, 256, 257, 319, 320, 321, 511, 512, 513, 1000, 1023, 1024, 1025, 4095, 4096, 4097]))
    msgs = ["a" * n for n in lengths]
    prog = "import crypto\n\nfun main():\n" + "".join(f"    print(crypto.sha256_hex({wh_lit(m)}))\n" for m in msgs)
    out = build_and_run(work, "lengths", prog).split("\n")
    for m, got in zip(msgs, out):
        assert got == hashlib.sha256(m.encode()).hexdigest(), f"length {len(m)}"
    assert len(out) >= len(msgs)


def test_utf8_and_escape_sequences_hash_their_actual_bytes(work):
    msgs = ["héllo wörld", "日本語のテキスト", "emoji 😀 ✓", "tab\there", "line1\nline2", 'quote " inside', "back\\slash", "mixed é\n\t\"\\ end",
            "\u0000".replace("\u0000", "nul-free"), " leading and trailing  ", "x" * 63 + "é", "é" * 100]
    prog = "import crypto\n\nfun main():\n" + "".join(f"    print(crypto.sha256_hex({wh_lit(m)}))\n" for m in msgs)
    out = build_and_run(work, "utf8", prog).split("\n")
    for m, got in zip(msgs, out):
        assert got == hashlib.sha256(m.encode("utf-8")).hexdigest(), repr(m)


def find_inputs_with_digest_byte(byte_pred, seed_prefix, count=1):
    found, i = [], 0
    while len(found) < count:
        s = f"{seed_prefix}{i}"
        if byte_pred(hashlib.sha256(s.encode()).digest()):
            found.append(s)
        i += 1
    return found


def test_sha256_bytes_value_prints_exactly_like_python_bytes_repr(work):
    """quote selection and escapes: \\' \\" \\\\ \\t \\n \\r \\xNN are all exercised by real digests."""
    preds = {
        "single quote only": lambda d: b"'" in d and b'"' not in d,
        "both quotes": lambda d: b"'" in d and b'"' in d,
        "double quote only": lambda d: b'"' in d and b"'" not in d,
        "backslash": lambda d: b"\\" in d,
        "tab": lambda d: b"\t" in d,
        "newline": lambda d: b"\n" in d,
        "carriage return": lambda d: b"\r" in d,
        "plain ascii": lambda d: all(0x20 <= c < 0x7f and c not in (0x27, 0x22, 0x5c) for c in d[:8]),
        "high bytes": lambda d: any(c >= 0x80 for c in d),
    }
    msgs = []
    for label, pred in preds.items():
        msgs += find_inputs_with_digest_byte(pred, f"k-{label}-", 2)
    msgs += ["abc", ""]
    prog = "import crypto\n\nfun main():\n" + "".join(f"    print(crypto.sha256({wh_lit(m)}))\n" for m in msgs)
    out = build_and_run(work, "bytesrepr", prog).split("\n")
    for m, got in zip(msgs, out):
        assert got == repr(hashlib.sha256(m.encode()).digest()), f"{m!r}: {got}"
    reprs = out[:len(msgs)]
    assert any(r.startswith('b"') for r in reprs) and any("\\\\" in r for r in reprs) and any("\\t" in r for r in reprs)
    assert any("\\n" in r for r in reprs) and any("\\r" in r for r in reprs) and any("\\'" in r for r in reprs)


def test_native_exe_output_is_byte_identical_to_the_interpreter(work):
    prog = """import crypto

fun main():
    print(crypto.sha256_hex("abc"))
    print(crypto.sha256("abc"))
    print(crypto.hex_encode(crypto.sha256("abc")))
    print(crypto.sha256_hex(crypto.sha256_hex("abc")))
    print(crypto.hex_encode(crypto.sha256(crypto.sha256("abc"))))
    let s = "héllo\\nworld"
    let h = crypto.sha256_hex(s)
    print(h)
    print(s)
    print(crypto.sha256(s))
"""
    native = build_and_run(work, "equiv", prog)
    assert native.replace("\r\n", "\n") == vm_run(prog), "interpreter and native build must print the same bytes"
    lines = native.split("\n")
    assert lines[0] == hashlib.sha256(b"abc").hexdigest() and lines[2] == lines[0]
    assert lines[3] == hashlib.sha256(hashlib.sha256(b"abc").hexdigest().encode()).hexdigest()
    assert lines[4] == hashlib.sha256(hashlib.sha256(b"abc").digest()).hexdigest()


def test_arguments_can_be_variables_function_results_and_expressions(work):
    prog = """import crypto

fun main():
    let who = "world"
    let other = "hello"
    let a = crypto.sha256_hex(who)
    let b = crypto.sha256_hex(other)
    let again = crypto.sha256_hex(who)
    print(a)
    print(b)
    print(again)
    print(who)
"""
    out = build_and_run(work, "args", prog).split("\n")
    assert out[0] == hashlib.sha256(b"world").hexdigest() == out[2]
    assert out[1] == hashlib.sha256(b"hello").hexdigest()
    assert out[3] == "world", "hashing must borrow its argument, not consume it"


def test_works_alongside_the_cli_runtime(work):
    prog = """import crypto

fun main():
    let v = env("WH251_INPUT", "fallback")
    print(crypto.sha256_hex(v))
"""
    assert build_and_run(work, "cli", prog, {"WH251_INPUT": "from-env"}).split("\n")[0] == hashlib.sha256(b"from-env").hexdigest()
    assert build_and_run(work, "cli2", prog, {"WH251_INPUT": ""}).split("\n")[0] == hashlib.sha256(b"").hexdigest()
    rs = compile_whisper_to_rust(work / "cli.wh")
    assert "Whisper CLI runtime (WHISP-239)" in rs, "the CLI runtime must still be injected alongside the hash runtime"


def test_hashing_is_deterministic_and_allocation_heavy_input_is_fast(work):
    big = "0123456789abcdef" * 4096  # 64 KiB
    prog = "import crypto\n\nfun main():\n" + "    print(crypto.sha256_hex(" + wh_lit(big) + "))\n" * 3
    a = build_and_run(work, "det1", prog)
    b = build_and_run(work, "det2", prog)
    assert a == b and a.split("\n")[0] == hashlib.sha256(big.encode()).hexdigest()
    assert len(set(a.split("\n")[:3])) == 1


# ====================================================================== translator + runtime emission (no rustc needed)
def test_programs_that_do_not_hash_pay_nothing(work):
    src = work / "nohash.wh"
    src.write_text("fun main():\n    print(\"no crypto here\")\n", encoding="utf-8")
    rs = compile_whisper_to_rust(src)
    assert "sha256" not in rs.lower(), "programs that never hash must not carry any hashing code"
    assert build_and_run(work, "nohash2", "fun main():\n    print(\"no crypto here\")\n").strip() == "no crypto here"


if __name__ == "__main__":
    rc = pytest.main([__file__, "-q", "-p", "no:cacheprovider"])
    if rc == 0:
        print("PASS: native executables compute SHA-256 identically to NIST vectors, hashlib and the interpreter")
        print("WHISP-251 PASS")
    raise SystemExit(rc)
