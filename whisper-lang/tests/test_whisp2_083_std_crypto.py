"""Oracle and edge tests for the self-hosted pure-Whisper crypto module."""
from __future__ import annotations

import hashlib
import hmac
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DELIVERABLE = ROOT / "whisper_lang" / "selfhost" / "std_crypto.wh"
PASS_TOKEN = "WHISP2_083_R2_OK"


def load_api():
    from whisper_lang.vm.full_runtime import run_whisper_program

    _, _, env = run_whisper_program(
        DELIVERABLE.read_text(encoding="utf-8"),
        source_path=DELIVERABLE.resolve(), call_main=False,
    )
    return env


@pytest.mark.parametrize("size", (0, 1, 3, 55, 56, 63, 64, 65, 127, 128, 257))
def test_sha256_matches_standard_oracle_at_padding_and_block_boundaries(size: int):
    data = (bytes(range(256)) * ((size + 255) // 256))[:size]
    actual = load_api()["sha256"](data)
    assert actual == hashlib.sha256(data).hexdigest()


def test_sha256_accepts_utf8_text_and_returns_raw_digest_bytes():
    api = load_api()
    text = "Whisper 🐝 cryptography — café"
    expected = hashlib.sha256(text.encode("utf-8")).digest()
    assert bytes(api["sha256_bytes"](text)) == expected
    assert api["sha256"](text) == expected.hex()


@pytest.mark.parametrize(
    "key,message",
    ((b"key", b"The quick brown fox jumps over the lazy dog"),
     (b"", b""), (bytes(range(100)), b"long key hashes before use"),
     (b"secret", bytes(range(128)))),
)
def test_hmac_sha256_matches_standard_oracle(key: bytes, message: bytes):
    assert load_api()["hmac_sha256"](key, message) == hmac.new(key, message, hashlib.sha256).hexdigest()


def test_bit_primitives_and_constant_time_comparison_contract():
    api = load_api()
    assert api["and32"](0xF0F0AA55, 0x0FF00FF0) == (0xF0F0AA55 & 0x0FF00FF0)
    assert api["xor32"](0xF0F0AA55, 0x0FF00FF0) == (0xF0F0AA55 ^ 0x0FF00FF0)
    assert api["rotr32"](0x12345678, 8) == 0x78123456
    compare = api["constant_time_equal"]
    assert compare(b"same", b"same")
    assert not compare(b"same", b"sAme")
    assert not compare(b"same", b"same\x00")


def test_deliverable_runs_known_vectors_as_whisper_source():
    result = subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", "run", str(DELIVERABLE)],
        cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        check=False, timeout=30,
    )
    assert result.returncode == 0, result.stdout
    assert result.stdout.strip().endswith(PASS_TOKEN)


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider", "-p", "no:tmpdir"])
    if result == 0:
        print("WHISP2_083_R2_TESTS_OK")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
