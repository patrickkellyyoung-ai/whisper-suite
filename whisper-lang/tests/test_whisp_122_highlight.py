import json
import subprocess
import sys
import threading
from dataclasses import asdict
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.frontend.lexer import LexerError, tokenize

SCRIPT = ROOT / "ide" / "js" / "highlight.js"


class HighlightedText(HTMLParser):
    def __init__(self, html):
        super().__init__(convert_charrefs=True)
        self.category = None
        self.pieces = []
        self.tags = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        assert tag == "span"
        self.category = dict(attrs)["class"]

    def handle_endtag(self, tag):
        self.category = None

    def handle_data(self, text):
        self.pieces.append((self.category, text))

    def source(self):
        return "".join(text for _, text in self.pieces)

    def text_for(self, category):
        return [text for kind, text in self.pieces if kind == "wh-token-" + category]


def compiler_payload(source):
    return {"source": source, "tokens": [asdict(token) for token in tokenize(source)]}


def node(*arguments):
    return subprocess.run(["node", str(SCRIPT), *arguments], capture_output=True,
                          text=True, encoding="utf-8", timeout=20)


def highlighted(source):
    result = node("--json", json.dumps(compiler_payload(source)))
    assert result.returncode == 0, result.stderr
    return HighlightedText(json.loads(result.stdout)["html"])


def test_highlights_exact_standalone_lexer_tokens_without_relexing_strings_or_comments():
    source = 'let value = "fn <img src=x> # let"\n# if "not a string token"\nprint(value + 12.5)\n'
    parsed = highlighted(source)
    assert parsed.source() == source
    assert parsed.text_for("keyword") == ["let"]
    assert parsed.text_for("string") == ['"fn <img src=x> # let"']
    assert parsed.text_for("number") == ["12.5"]
    assert parsed.text_for("comment") == ['# if "not a string token"']
    assert "img" not in parsed.tags


def test_real_indentation_tokens_preserve_whitespace_and_unicode_code_point_offsets():
    source = '# rocket \U0001f680\r\nfn main():\r\n    let \u03b1 = "smile \U0001f600"\r\n    return \u03b1\r\n'
    parsed = highlighted(source)
    assert parsed.source() == source
    assert parsed.text_for("keyword") == ["fn", "let", "return"]
    assert "\u03b1" in parsed.text_for("identifier")
    assert parsed.text_for("string") == ['"smile \U0001f600"']
    assert parsed.text_for("comment") == ["# rocket \U0001f680\r"]
    print("compiler-backed highlight preserves CRLF, indentation and Unicode offsets")


def test_stale_incomplete_overlapping_and_invalid_token_ranges_fail_explicitly():
    payload = compiler_payload("let x = 3\n")
    invalid = [
        {**payload, "source": "var x = 3\n"},
        {**payload, "tokens": []},
        {**payload, "tokens": [payload["tokens"][0], payload["tokens"][0]]},
        {**payload, "tokens": [{"kind": "IDENT", "lexeme": "x", "span": {"start": -1, "end": 1}}]},
    ]
    for value in invalid:
        result = node("--json", json.dumps(value))
        assert result.returncode != 0 and result.stdout == ""
        assert "Error:" in result.stderr
    assert highlighted("# only comment\n\n").source() == "# only comment\n\n"


def test_live_http_adapter_uses_real_compiler_tokens_and_reports_compiler_errors():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/tokens":
                self.send_error(503, "compiler unavailable")
                return
            source = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["source"]
            try:
                payload = compiler_payload(source)
            except LexerError as error:
                self.send_error(400, str(error))
                return
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        source = "let x = 42\nprint(x)\n"
        result = node("--fetch-json", url + "/tokens", json.dumps(source))
        assert result.returncode == 0, result.stderr
        assert HighlightedText(json.loads(result.stdout)["html"]).source() == source
        failed = node("--fetch-json", url + "/tokens", json.dumps('let x = "unterminated'))
        assert failed.returncode != 0 and "HTTP 400" in failed.stderr
        unavailable = node("--fetch-json", url + "/unavailable", json.dumps(source))
        assert unavailable.returncode != 0 and "HTTP 503" in unavailable.stderr
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def main():
    code = pytest.main([__file__, "-q", "-s"])
    if code == 0:
        print("WHISP-122 PASS: exact external compiler tokens, Unicode/CRLF, safe HTML and real HTTP adapter")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
