import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_http import emit_http_get, emit_http_helper, emit_http_post


def test_native_http_codegen():
    helper = emit_http_helper()
    assert "std::net::TcpStream" in helper
    assert "HTTP/1.1" in helper
    assert emit_http_get("127.0.0.1:8080", "/health") == 'http_request("127.0.0.1:8080", "GET", "/health", "")'
    assert emit_http_post("127.0.0.1:8080", "/api", '"{}"') == 'http_request("127.0.0.1:8080", "POST", "/api", "{}")'


if __name__ == "__main__":
    test_native_http_codegen()
    print("WHISP-250_PASS")
