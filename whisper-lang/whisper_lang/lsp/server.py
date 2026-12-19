"""Bounded UTF-8 stdio JSON-RPC with LSP lifecycle and full document sync."""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class ProtocolError(ValueError):
    def __init__(self, message: str, *, recoverable: bool = False):
        self.recoverable = recoverable
        super().__init__(message)


class RequestError(ValueError):
    def __init__(self, code: int, message: str):
        self.code = code
        super().__init__(message)


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _nonfinite(value):
    raise ValueError(f"nonfinite JSON number: {value}")


def read_message(stream: BinaryIO, *, max_bytes: int = 8 * 1024 * 1024):
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ProtocolError("JSON-RPC body limit must be a positive integer")
    headers: dict[bytes, bytes] = {}
    header_bytes = 0
    while True:
        line = stream.readline(65537)
        if not line:
            if not headers and header_bytes == 0:
                return None
            raise ProtocolError("truncated JSON-RPC headers")
        header_bytes += len(line)
        if header_bytes > 65536 or not line.endswith(b"\n"):
            raise ProtocolError("JSON-RPC headers exceed limit or are truncated")
        if line in (b"\r\n", b"\n"):
            break
        key, separator, value = line.rstrip(b"\r\n").partition(b":")
        key = key.strip().lower()
        if not separator or not key or key in headers:
            raise ProtocolError("malformed or duplicate JSON-RPC header")
        headers[key] = value.strip()
    length = headers.get(b"content-length")
    if length is None or not length.isdigit():
        raise ProtocolError("missing or invalid Content-Length")
    normalized = length.lstrip(b"0") or b"0"
    if len(normalized) > len(str(max_bytes)):
        raise ProtocolError("JSON-RPC body size exceeds the configured limit")
    size = int(normalized)
    if size <= 0 or size > max_bytes:
        raise ProtocolError("JSON-RPC body size is outside the configured limit")
    pieces, remaining = [], size
    while remaining:
        piece = stream.read(remaining)
        if not piece:
            raise ProtocolError("truncated JSON-RPC body")
        pieces.append(piece)
        remaining -= len(piece)
    try:
        return json.loads(b"".join(pieces).decode("utf-8"),
                          object_pairs_hook=_object, parse_constant=_nonfinite)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ProtocolError(f"invalid JSON-RPC JSON: {exc}", recoverable=True) from exc


def write_message(stream: BinaryIO, payload: dict) -> None:
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    stream.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
    stream.flush()


@dataclass(frozen=True)
class Document:
    uri: str
    language_id: str
    version: int
    text: str


class LanguageServer:
    def __init__(self):
        self.documents: dict[str, Document] = {}
        from whisper_lang.lsp.lsp_nav_v2 import NavigationIndex

        self.navigation = NavigationIndex()
        self.initialized = False
        self.shutdown_requested = False
        self.exit_code: int | None = None

    @staticmethod
    def _error(identifier, code: int, message: str) -> dict:
        return {"jsonrpc": "2.0", "id": identifier, "error": {"code": code, "message": message}}

    @staticmethod
    def _text(value, name: str) -> str:
        if not isinstance(value, str) or not value:
            raise RequestError(-32602, f"{name} must be a nonempty string")
        return value

    @staticmethod
    def _version(value) -> int:
        if type(value) is not int:
            raise RequestError(-32602, "document version must be an integer")
        return value

    def _publish(self, document: Document) -> dict:
        from whisper_lang.cli.lsp import _diagnostics

        return {"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics",
                "params": _diagnostics(document.uri, document.text)}

    def _document(self, params: dict) -> dict:
        document = params.get("textDocument")
        if not isinstance(document, dict):
            raise RequestError(-32602, "textDocument must be an object")
        self._text(document.get("uri"), "document URI")
        return document

    def _dispatch(self, method: str, params: dict, request: bool):
        if method == "exit":
            if request:
                raise RequestError(-32600, "exit must be a notification")
            self.exit_code = 0 if self.shutdown_requested else 1
            return None, []
        if method == "initialize":
            if not request or self.initialized:
                raise RequestError(-32600, "initialize must be a single request")
            roots = []
            root_uri = params.get("rootUri")
            if root_uri is not None:
                if not isinstance(root_uri, str):
                    raise RequestError(-32602, "rootUri must be a URI string or null")
                roots.append(root_uri)
            folders = params.get("workspaceFolders", [])
            if folders is not None:
                if not isinstance(folders, list):
                    raise RequestError(-32602, "workspaceFolders must be an array")
                for folder in folders:
                    if not isinstance(folder, dict) or not isinstance(folder.get("uri"), str):
                        raise RequestError(-32602, "each workspace folder requires a URI string")
                    roots.append(folder["uri"])
            self.navigation.set_workspace_roots(roots)
            self.initialized = True
            from whisper_lang.ecosystem.lsp_semantic import LEGEND

            return {"capabilities": {
                        "textDocumentSync": 1,
                        "positionEncoding": "utf-16",
                        "definitionProvider": True,
                        "referencesProvider": True,
                        "workspaceSymbolProvider": True,
                        "semanticTokensProvider": {
                            "legend": LEGEND,
                            "full": True,
                            "range": False,
                        },
                    },
                    "serverInfo": {"name": "whisper-lsp", "version": "0.1.0"}}, []
        if not self.initialized:
            raise RequestError(-32002, "server is not initialized")
        if self.shutdown_requested:
            raise RequestError(-32600, "server has shut down")
        if method == "textDocument/semanticTokens/full":
            if not request:
                raise RequestError(-32600, "semanticTokens/full must be a request")
            document = self._document(params)
            opened = self.documents.get(document["uri"])
            if opened is None:
                return {"data": []}, []
            from whisper_lang.ecosystem.lsp_semantic import semantic_tokens_full

            return semantic_tokens_full(opened.text), []
        if method == "shutdown":
            if not request:
                raise RequestError(-32600, "shutdown must be a request")
            self.shutdown_requested = True
            return None, []
        if method == "initialized":
            if request:
                raise RequestError(-32600, "initialized must be a notification")
            return None, []
        if method in ("textDocument/definition", "textDocument/references"):
            if not request:
                raise RequestError(-32600, f"{method} must be a request")
            document = self._document(params)
            uri = document["uri"]
            if uri not in self.documents:
                return (None if method.endswith("definition") else []), []
            position = params.get("position")
            if (not isinstance(position, dict) or type(position.get("line")) is not int
                    or type(position.get("character")) is not int
                    or position["line"] < 0 or position["character"] < 0):
                raise RequestError(-32602, "position requires nonnegative integer line and character")
            if method.endswith("definition"):
                return self.navigation.definition(uri, position), []
            context = params.get("context", {})
            if not isinstance(context, dict):
                raise RequestError(-32602, "references context must be an object")
            include = context.get("includeDeclaration", True)
            if type(include) is not bool:
                raise RequestError(-32602, "includeDeclaration must be a boolean")
            return self.navigation.references(uri, position, include_declaration=include), []
        if method == "workspace/symbol":
            if not request:
                raise RequestError(-32600, "workspace/symbol must be a request")
            query = params.get("query", "")
            if not isinstance(query, str):
                raise RequestError(-32602, "workspace symbol query must be a string")
            return self.navigation.workspace_symbols(query), []
        if method in ("textDocument/didOpen", "textDocument/didChange", "textDocument/didClose"):
            if request:
                raise RequestError(-32600, "document synchronization must be a notification")
            raw = self._document(params)
            uri = raw["uri"]
            if method.endswith("didOpen"):
                if uri in self.documents or not isinstance(raw.get("text"), str):
                    raise RequestError(-32602, "document already open or text is not a string")
                language = self._text(raw.get("languageId"), "languageId")
                document = Document(uri, language, self._version(raw.get("version")), raw["text"])
            elif method.endswith("didChange"):
                if uri not in self.documents:
                    raise RequestError(-32602, "cannot change a document that is not open")
                previous = self.documents[uri]
                version = self._version(raw.get("version"))
                if version <= previous.version:
                    raise RequestError(-32602, "document version must increase")
                changes = params.get("contentChanges")
                if (not isinstance(changes, list) or not changes
                        or any(not isinstance(change, dict) or not isinstance(change.get("text"), str)
                               or "range" in change for change in changes)):
                    raise RequestError(-32602, "full-sync contentChanges requires text and no ranges")
                document = Document(uri, previous.language_id, version, changes[-1]["text"])
            else:
                if uri not in self.documents:
                    raise RequestError(-32602, "cannot close a document that is not open")
                del self.documents[uri]
                self.navigation.remove_document(uri)
                return None, [{"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics",
                               "params": {"uri": uri, "diagnostics": []}}]
            notification = self._publish(document)
            self.documents[uri] = document
            self.navigation.update_document(uri, document.text)
            return None, [notification]
        raise RequestError(-32601, f"method not found: {method}")

    def handle_message(self, message) -> list[dict]:
        if (not isinstance(message, dict) or message.get("jsonrpc") != "2.0"
                or not isinstance(message.get("method"), str)
                or ("id" in message and message["id"] is not None
                    and type(message["id"]) not in (int, str))):
            return [self._error(None, -32600, "invalid JSON-RPC request")]
        request = "id" in message
        params = message.get("params", {})
        if params is None:
            params = {}
        try:
            if not isinstance(params, dict):
                raise RequestError(-32602, "LSP params must be an object")
            result, notifications = self._dispatch(message["method"], params, request)
            response = [{"jsonrpc": "2.0", "id": message["id"], "result": result}] if request else []
            return response + notifications
        except RequestError as exc:
            if request:
                return [self._error(message["id"], exc.code, str(exc))]
            return [{"jsonrpc": "2.0", "method": "window/logMessage",
                     "params": {"type": 1, "message": str(exc)}}]


def serve_stdio(stdin: BinaryIO, stdout: BinaryIO) -> int:
    server = LanguageServer()
    while server.exit_code is None:
        try:
            message = read_message(stdin)
        except ProtocolError as exc:
            write_message(stdout, server._error(None, -32700, str(exc)))
            if not exc.recoverable:
                return 1
            continue
        if message is None:
            return 0 if server.shutdown_requested else 1
        for response in server.handle_message(message):
            write_message(stdout, response)
    return server.exit_code


def main() -> int:
    return serve_stdio(sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    raise SystemExit(main())
