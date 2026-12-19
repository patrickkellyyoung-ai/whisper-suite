import base64
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import unquote, urlparse


class ResourceNotFoundError(KeyError):
    """Raised when an MCP resource URI cannot be resolved."""


@dataclass(frozen=True)
class ResourceDescriptor:
    uri: str
    name: str
    mime_type: str = "text/plain"
    description: str = ""
    server: str = "default"


class MCPResourceBridge:
    """MCP resources/list & resources/read URI bridge for Whisper APEX v2.0 Studio."""

    def __init__(self, allowed_roots: list[str | Path] | None = None):
        self._resources: dict[str, ResourceDescriptor] = {}
        self._readers: dict[str, Callable[[str], str | bytes]] = {}
        self._scheme_handlers: dict[str, Callable[[str], tuple[str, str | bytes]]] = {}
        self.allowed_roots = [Path(r).resolve() for r in (allowed_roots or [])]

    def register_resource(
        self,
        uri: str,
        name: str,
        reader: Callable[[str], str | bytes],
        mime_type: str = "text/plain",
        description: str = "",
        server: str = "default",
    ) -> ResourceDescriptor:
        if not uri or "://" not in uri:
            raise ValueError(f"Invalid MCP resource URI: {uri!r}")
        desc = ResourceDescriptor(
            uri=uri,
            name=name,
            mime_type=mime_type,
            description=description,
            server=server,
        )
        self._resources[uri] = desc
        self._readers[uri] = reader
        return desc

    def register_scheme_handler(
        self,
        scheme: str,
        handler: Callable[[str], tuple[str, str | bytes]],
    ) -> None:
        self._scheme_handlers[scheme.lower()] = handler

    def list_resources(
        self,
        server: str | None = None,
        cursor: int = 0,
        limit: int = 50,
    ) -> dict:
        items = list(self._resources.values())
        if server is not None:
            items = [r for r in items if r.server == server]
        items.sort(key=lambda r: r.uri)
        page = items[cursor : cursor + limit]
        next_cursor = cursor + limit if (cursor + limit) < len(items) else None
        return {
            "resources": [
                {
                    "uri": r.uri,
                    "name": r.name,
                    "mimeType": r.mime_type,
                    "description": r.description,
                    "server": r.server,
                }
                for r in page
            ],
            "nextCursor": next_cursor,
        }

    def _read_file_uri(self, uri: str) -> tuple[str, str | bytes]:
        parsed = urlparse(uri)
        raw_path = unquote(parsed.path)
        if raw_path.startswith("/") and len(raw_path) > 2 and raw_path[2] == ":":
            raw_path = raw_path[1:]
        target = Path(raw_path).resolve()
        if self.allowed_roots and not any(
            target == root or root in target.parents for root in self.allowed_roots
        ):
            raise PermissionError(f"URI outside allowed roots: {uri}")
        if not target.is_file():
            raise ResourceNotFoundError(f"File resource not found: {uri}")
        mime, _ = mimetypes.guess_type(str(target))
        mime = mime or "application/octet-stream"
        data = target.read_bytes()
        if mime.startswith("text/") or mime in ("application/json", "application/javascript"):
            return mime, data.decode("utf-8", errors="replace")
        return mime, data

    def read_resource(self, uri: str) -> dict:
        if not uri or "://" not in uri:
            raise ValueError(f"Invalid MCP resource URI: {uri!r}")

        if uri in self._readers:
            desc = self._resources[uri]
            payload = self._readers[uri](uri)
            mime = desc.mime_type
        else:
            scheme = urlparse(uri).scheme.lower()
            if scheme in self._scheme_handlers:
                mime, payload = self._scheme_handlers[scheme](uri)
            elif scheme == "file":
                mime, payload = self._read_file_uri(uri)
            else:
                raise ResourceNotFoundError(f"No resource or scheme handler for {uri}")

        if isinstance(payload, bytes):
            content_entry = {
                "uri": uri,
                "mimeType": mime,
                "blob": base64.b64encode(payload).decode("ascii"),
            }
        else:
            content_entry = {
                "uri": uri,
                "mimeType": mime,
                "text": str(payload),
            }
        return {"contents": [content_entry]}
