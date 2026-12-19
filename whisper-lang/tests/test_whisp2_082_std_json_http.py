"""Execute the self-hosted JSON and HTTP stdlib checks (WHISP2-082-R2).

Runs selfhost/std_json_http.wh through the Whisper CLI. Its main() asserts:
JSON round trips (nested containers, integers, booleans, null, empty containers,
whitespace), escape decoding and encoding, duplicate-key handling, rejection of
ten malformed inputs (trailing commas, leading zeros, fractions, exponents,
truncated literals, unterminated strings, unsupported \\u escapes, trailing data),
HTTP request parsing with Content-Length framing, rejection of a short body, and
exact HTTP response framing.
"""
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DELIVERABLE = ROOT / "whisper_lang" / "selfhost" / "std_json_http.wh"


def test_std_json_http_runtime_checks_pass():
    result = subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", "run", str(DELIVERABLE)],
        cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        check=False, timeout=120,
    )
    assert result.returncode == 0, result.stdout
    assert result.stdout.strip().endswith("WHISP2_082_R2_OK")


def test_std_json_http_source_defines_the_api():
    source = DELIVERABLE.read_text(encoding="utf-8")
    for implementation in ("fn json_loads", "fn json_dumps", "fn parse_request",
                            "fn build_response", "fn json_response", "fn parse_value",
                            "fn parse_string", "fn parse_number", "fn escape_string",
                            "fn word_true", "fn word_false"):
        assert implementation in source


if __name__ == "__main__":
    test_std_json_http_runtime_checks_pass()
    test_std_json_http_source_defines_the_api()
    print("WHISP2-082-R2 PASS")
