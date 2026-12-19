import time
from dataclasses import dataclass
from typing import Callable


@dataclass
class TokenBundle:
    access_token: str
    expires_at: float
    refresh_token: str | None = None
    token_type: str = "Bearer"


class MCPAuthHook:
    """OAuth/Bearer token header injection & automatic refresh hook for MCP clients."""

    def __init__(self, refresh_skew_s: float = 30.0):
        self.refresh_skew_s = float(refresh_skew_s)
        self._tokens: dict[str, TokenBundle] = {}
        self._refreshers: dict[str, Callable[[str, TokenBundle | None], TokenBundle]] = {}

    def configure_server(
        self,
        server: str,
        initial_token: TokenBundle,
        refresh_fn: Callable[[str, TokenBundle | None], TokenBundle] | None = None,
    ) -> None:
        self._tokens[server] = initial_token
        if refresh_fn is not None:
            self._refreshers[server] = refresh_fn

    def is_expiring(self, server: str, now: float | None = None) -> bool:
        bundle = self._tokens.get(server)
        if not bundle:
            return True
        ts = float(now if now is not None else time.time())
        return ts >= (bundle.expires_at - self.refresh_skew_s)

    def refresh(self, server: str) -> TokenBundle:
        refresher = self._refreshers.get(server)
        if not refresher:
            raise RuntimeError(f"No refresh_fn configured for MCP server: {server}")
        new_bundle = refresher(server, self._tokens.get(server))
        self._tokens[server] = new_bundle
        return new_bundle

    def get_headers(self, server: str, now: float | None = None) -> dict[str, str]:
        if server not in self._tokens and server not in self._refreshers:
            return {}
        if self.is_expiring(server, now=now):
            self.refresh(server)
        bundle = self._tokens[server]
        return {"Authorization": f"{bundle.token_type} {bundle.access_token}"}

    def handle_unauthorized(self, server: str) -> dict[str, str]:
        self.refresh(server)
        bundle = self._tokens[server]
        return {"Authorization": f"{bundle.token_type} {bundle.access_token}"}
