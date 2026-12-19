"""Minimal Whisper LSP server over stdio (Content-Length framed JSON-RPC).

Capabilities: initialize/shutdown handshake, textDocumentSync=1 (full),
and publishDiagnostics from the same lexer/parser checks as
``whisper check`` on didOpen/didChange. Unknown requests get a JSON-RPC
method-not-found error instead of silence. Exit code follows the LSP
convention: 0 after a shutdown request, 1 on EOF without one.
"""
from __future__ import annotations

import json
import sys
from typing import Any, BinaryIO

from whisper_lang.cli.main import check_source


def _read_message(stream: BinaryIO) -> dict[str, Any] | None:
    headers: dict[str, str] = {}
    while True:
        line = stream.readline()
        if not line:
            return None
        line = line.strip()
        if not line:
            break
        key, _, value = line.partition(b":")
        headers[key.decode().lower()] = value.decode().strip()
    length = int(headers.get("content-length", "0") or 0)
    if length <= 0:
        return None
    body = stream.read(length)
    return json.loads(body.decode("utf-8"))


def _write_message(stream: BinaryIO, payload: dict[str, Any]) -> None:
    body = json.dumps(payload).encode("utf-8")
    stream.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
    stream.flush()


def _diagnostics(uri: str, text: str) -> dict[str, Any]:
    diags = []
    for err in check_source(text):
        # check_source messages start with "line N: ..."
        line_no = 0
        message = err
        if err.startswith("line "):
            head, _, rest = err.partition(":")
            try:
                line_no = max(0, int(head.split()[1]) - 1)
            except (ValueError, IndexError):
                pass
            message = rest.strip() or err
        diags.append({"range": {"start": {"line": line_no, "character": 0},
                                "end": {"line": line_no, "character": 1}},
                      "severity": 1, "source": "whisper", "message": message})
    return {"uri": uri, "diagnostics": diags}


def serve_stdio(stdin: BinaryIO, stdout: BinaryIO) -> int:
    from whisper_lang.lsp.server import serve_stdio as serve

    return serve(stdin, stdout)


if __name__ == "__main__":
    raise SystemExit(serve_stdio(sys.stdin.buffer, sys.stdout.buffer))
