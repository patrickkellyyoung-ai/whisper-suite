"""Multi-server MCP tool name namespacing and collision resolver (APEX2-046-R2).

Several MCP servers can expose tools with the same name (``search``, ``read``).
The model sees one flat tool list, and OpenAI-style function names must match
``^[A-Za-z0-9_-]{1,64}$``. This module:

  * registers each server with its tool names,
  * exposes every tool as ``<server>__<tool>`` (sanitised to the allowed charset),
  * truncates overlong names to 64 characters with a stable hash suffix,
  * resolves an exposed name back to ``(server_id, tool_name)``.

Naming is deterministic: the same registrations always produce the same names,
and two different (server, tool) pairs never share an exposed name.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

MAX_NAME_LEN = 64
SEP = "__"
_ALLOWED = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class NamespaceError(Exception):
    """Raised for invalid server ids, duplicate servers, or unknown names."""


@dataclass(frozen=True)
class ExposedTool:
    exposed_name: str
    server_id: str
    tool_name: str
    collides: bool  # True when the bare tool name is offered by more than one server


def _sanitize(part: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", part).strip("_")
    return cleaned or "x"


def _compose(server_id: str, tool_name: str) -> str:
    raw = f"{_sanitize(server_id)}{SEP}{_sanitize(tool_name)}"
    if len(raw) <= MAX_NAME_LEN:
        return raw
    digest = hashlib.sha256(f"{server_id}\x00{tool_name}".encode("utf-8")).hexdigest()[:8]
    keep = MAX_NAME_LEN - len(digest) - 1
    return f"{raw[:keep]}_{digest}"


class NamespaceResolver:
    def __init__(self) -> None:
        self._servers: Dict[str, List[str]] = {}
        self._by_exposed: Dict[str, Tuple[str, str]] = {}
        self._exposed_for: Dict[Tuple[str, str], str] = {}

    def register_server(self, server_id: str, tool_names: Iterable[str]) -> List[ExposedTool]:
        if not isinstance(server_id, str) or not server_id.strip():
            raise NamespaceError("server_id must be a non-empty string")
        if server_id in self._servers:
            raise NamespaceError(f"server {server_id!r} is already registered")
        names = []
        for t in tool_names:
            if not isinstance(t, str) or not t.strip():
                raise NamespaceError(f"invalid tool name from {server_id!r}: {t!r}")
            if t in names:
                raise NamespaceError(f"duplicate tool {t!r} within server {server_id!r}")
            names.append(t)
        self._servers[server_id] = names

        for t in names:
            exposed = _compose(server_id, t)
            if exposed in self._by_exposed:
                # Only possible through sanitising or hash truncation; never silently reuse.
                raise NamespaceError(
                    f"exposed name {exposed!r} collides with {self._by_exposed[exposed]!r}"
                )
            self._by_exposed[exposed] = (server_id, t)
            self._exposed_for[(server_id, t)] = exposed
        return self.exposed_tools()

    def unregister_server(self, server_id: str) -> None:
        if server_id not in self._servers:
            raise NamespaceError(f"server {server_id!r} is not registered")
        for t in self._servers.pop(server_id):
            exposed = self._exposed_for.pop((server_id, t))
            del self._by_exposed[exposed]

    def exposed_tools(self) -> List[ExposedTool]:
        counts: Dict[str, int] = {}
        for names in self._servers.values():
            for t in names:
                counts[t] = counts.get(t, 0) + 1
        out = []
        for server_id in sorted(self._servers):
            for t in self._servers[server_id]:
                out.append(
                    ExposedTool(
                        exposed_name=self._exposed_for[(server_id, t)],
                        server_id=server_id,
                        tool_name=t,
                        collides=counts[t] > 1,
                    )
                )
        return out

    def resolve(self, exposed_name: str) -> Tuple[str, str]:
        if not isinstance(exposed_name, str) or not _ALLOWED.match(exposed_name):
            raise NamespaceError(f"invalid exposed name: {exposed_name!r}")
        try:
            return self._by_exposed[exposed_name]
        except KeyError:
            raise NamespaceError(f"no tool exposed as {exposed_name!r}") from None

    def exposed_name_for(self, server_id: str, tool_name: str) -> Optional[str]:
        return self._exposed_for.get((server_id, tool_name))


def main() -> int:
    r = NamespaceResolver()
    r.register_server("github", ["search", "read"])
    r.register_server("docs", ["search"])
    names = sorted(t.exposed_name for t in r.exposed_tools())
    assert names == ["docs__search", "github__read", "github__search"], names
    assert r.resolve("docs__search") == ("docs", "search")
    print("namespace_resolver self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
