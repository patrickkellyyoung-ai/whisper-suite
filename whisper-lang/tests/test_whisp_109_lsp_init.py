"""Actual byte-framed client/server handshake and document lifecycle."""
import io
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from whisper_lang.lsp.server import LanguageServer, ProtocolError, read_message, write_message


def packet(method, params=None, identifier=None):
    message = {"jsonrpc": "2.0", "method": method, "params": {} if params is None else params}
    if identifier is not None:
        message["id"] = identifier
    return message


def frames(messages):
    stream = io.BytesIO()
    for message in messages:
        write_message(stream, message)
    return stream.getvalue()


def decode(data):
    stream, result = io.BytesIO(data), []
    while (message := read_message(stream)) is not None:
        result.append(message)
    return result


def opened(uri="file:///sample.wh"):
    return packet("textDocument/didOpen", {"textDocument": {
        "uri": uri, "languageId": "whisper", "version": 1, "text": "let x = 1\n"}})


@pytest.mark.parametrize("command", [
    [sys.executable, "-m", "whisper_lang.cli.main", "lsp"],
    [sys.executable, str(ROOT / "whisper_lang" / "lsp" / "server.py")],
])
def test_real_stdio_client_handshake_changes_and_close(command):
    uri = "file:///sample.wh"
    requests = [
        packet("initialize", {"processId": None, "capabilities": {}}, 1),
        packet("initialized"), opened(uri),
        packet("textDocument/didChange", {"textDocument": {"uri": uri, "version": 2},
               "contentChanges": [{"text": "print(missing)\n"}]}),
        packet("textDocument/didClose", {"textDocument": {"uri": uri}}),
        packet("unknown/method", identifier="request"),
        packet("shutdown", identifier=2), packet("exit"),
    ]
    run = subprocess.run(command, input=frames(requests), cwd=ROOT,
                         capture_output=True, timeout=10)
    assert run.returncode == 0, run.stderr.decode(errors="replace")
    responses = decode(run.stdout)
    assert responses[0]["id"] == 1
    assert responses[0]["result"]["capabilities"]["textDocumentSync"] == 1
    diagnostics = [response["params"] for response in responses
                   if response.get("method") == "textDocument/publishDiagnostics"]
    assert diagnostics[0]["diagnostics"] == []
    assert diagnostics[1]["diagnostics"] and "missing" in diagnostics[1]["diagnostics"][0]["message"]
    assert diagnostics[2] == {"uri": uri, "diagnostics": []}
    assert next(response for response in responses if response.get("id") == "request")["error"]["code"] == -32601
    assert responses[-1] == {"jsonrpc": "2.0", "id": 2, "result": None}


def test_state_versions_invalid_changes_and_shutdown_are_explicit():
    server = LanguageServer()
    assert server.handle_message(packet("unknown", identifier=1))[0]["error"]["code"] == -32002
    server.handle_message(packet("initialize", identifier=2))
    server.handle_message(opened())
    original = server.documents["file:///sample.wh"]
    bad = packet("textDocument/didChange", {"textDocument": {"uri": original.uri, "version": 1},
                 "contentChanges": [{"text": "stale"}]})
    assert server.handle_message(bad)[0]["method"] == "window/logMessage"
    assert server.documents[original.uri] == original
    bad["params"]["textDocument"]["version"] = 2
    bad["params"]["contentChanges"][0]["range"] = {}
    assert "no ranges" in server.handle_message(bad)[0]["params"]["message"]
    assert server.documents[original.uri] == original
    server.handle_message(packet("shutdown", identifier=3))
    assert server.handle_message(packet("initialize", identifier=4))[0]["error"]["code"] == -32600
    server.handle_message(packet("exit"))
    assert server.exit_code == 0


def test_utf8_lengths_and_fragmented_body():
    class Fragmented(io.BytesIO):
        def read(self, size=-1):
            return super().read(min(size, 2))

    message = packet("custom", {"text": "caf\u00e9 \U0001f600"}, 7)
    data = frames([message])
    assert read_message(Fragmented(data)) == message
    assert read_message(io.BytesIO(data)) == message
    with pytest.raises(ProtocolError):
        read_message(io.BytesIO(data[:-1]))


@pytest.mark.parametrize("data", [
    b"Content-Length: -1\r\n\r\n",
    b"Content-Length: 999999999\r\n\r\n",
    b"Content-Length: " + b"9" * 5000 + b"\r\n\r\n",
    b"Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}",
    b"BadHeader\r\n\r\n{}",
    b"Content-Length: 2\r\n",
])
def test_malformed_frames_fail_instead_of_silent_eof(data):
    with pytest.raises(ProtocolError):
        read_message(io.BytesIO(data))


def test_invalid_json_recovery_and_abnormal_exit_in_real_process():
    invalid = b'{"jsonrpc":"2.0","method":"x","method":"y"}'
    data = f"Content-Length: {len(invalid)}\r\n\r\n".encode() + invalid
    data += frames([packet("initialize", identifier=1), packet("exit")])
    run = subprocess.run([sys.executable, "-m", "whisper_lang.cli.main", "lsp"],
                         input=data, cwd=ROOT, capture_output=True, timeout=10)
    assert run.returncode == 1
    responses = decode(run.stdout)
    assert responses[0]["error"]["code"] == -32700
    assert responses[1]["id"] == 1
    server = LanguageServer()
    assert server.handle_message({"jsonrpc": "2.0", "id": True, "method": "initialize"})[0]["error"]["code"] == -32600


def main() -> int:
    rc = pytest.main([__file__, "-q"])
    if rc == 0:
        print("WHISP109_LSP_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
