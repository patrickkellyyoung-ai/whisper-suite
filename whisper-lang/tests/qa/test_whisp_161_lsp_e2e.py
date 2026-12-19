"""WHISP-161: Independent LSP client end-to-end verification.

Acceptance Test: Executable test verification passes for Independent LSP client end-to-end verification with sealed TEST RECEIPT.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


def _lsp_initialize():
    """Send initialize request to the LSP server and return response."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "whisper_lang.lsp.server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    request = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    body = json.dumps(request).encode()
    proc.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    proc.stdin.flush()
    headers = {}
    while True:
        line = proc.stdout.readline()
        if not line:
            break
        line = line.decode().strip()
        if line == "":
            break
        key, _, value = line.partition(":")
        headers[key.strip()] = value.strip()
    length = int(headers.get("Content-Length", "0"))
    body = proc.stdout.read(length)
    response = json.loads(body)
    proc.kill()
    return response


def test_lsp_initialize():
    response = _lsp_initialize()
    assert "result" in response
    assert response["result"]["serverInfo"]["name"] == "whisper-lsp"


def test_lsp_document_sync():
    """Open a document and verify diagnostics are published."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "whisper_lang.lsp.server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    # initialize
    request = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    body = json.dumps(request).encode()
    proc.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    proc.stdin.flush()
    # read initialize response
    headers = {}
    while True:
        line = proc.stdout.readline()
        if not line:
            break
        line = line.decode().strip()
        if line == "":
            break
        key, _, value = line.partition(":")
        headers[key.strip()] = value.strip()
    length = int(headers.get("Content-Length", "0"))
    proc.stdout.read(length)
    # initialized notification
    notif = {"jsonrpc": "2.0", "method": "initialized"}
    body = json.dumps(notif).encode()
    proc.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    proc.stdin.flush()
    # didOpen
    didopen = {"jsonrpc": "2.0", "method": "textDocument/didOpen", "params": {
        "textDocument": {"uri": "file:///test.wh", "languageId": "whisper", "version": 1, "text": "let x = 1\n"}}}
    body = json.dumps(didopen).encode()
    proc.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    proc.stdin.flush()
    # Read all available output
    import time
    time.sleep(0.5)
    output = proc.stdout.read1(65536) if hasattr(proc.stdout, "read1") else b""
    text = output.decode()
    assert "textDocument/publishDiagnostics" in text
    proc.kill()
    proc.wait()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
