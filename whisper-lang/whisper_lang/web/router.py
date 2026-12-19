"""Multi-page routing (@web.page) in one .wh file for Whisper Lang (WHISP-481).

Supports static routes (``/settings``) and parameterized routes
(``/users/{user_id}``) with navigation metadata and 404 handling.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Pattern, Tuple


class RouteNotFoundError(LookupError):
    """Raised when no registered @web.page matches the requested path."""


@dataclass(frozen=True)
class PageRoute:
    """Registered web page route."""

    path: str
    handler: Callable[..., Any]
    title: str
    regex: Pattern[str]
    param_names: Tuple[str, ...]


def _compile_route(path: str) -> Tuple[Pattern[str], Tuple[str, ...]]:
    if not path.startswith("/"):
        raise ValueError(f"Route path must start with '/': {path!r}")
    param_names: List[str] = []
    parts: List[str] = []
    for seg in path.strip("/").split("/"):
        if not seg:
            continue
        if seg.startswith("{") and seg.endswith("}") and len(seg) > 2:
            name = seg[1:-1]
            param_names.append(name)
            parts.append(f"(?P<{name}>[^/]+)")
        else:
            parts.append(re.escape(seg))
    pattern = "^/" + "/".join(parts) + "$" if parts else "^/$"
    return re.compile(pattern), tuple(param_names)


class WebRouter:
    """Multi-page decorator router for ``whisper serve``."""

    def __init__(self) -> None:
        self._routes: List[PageRoute] = []

    def page(self, path: str, title: Optional[str] = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator registering a page handler at ``path``."""
        regex, param_names = _compile_route(path)

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            route_title = title or fn.__name__.replace("_", " ").title()
            self._routes.append(
                PageRoute(
                    path=path,
                    handler=fn,
                    title=route_title,
                    regex=regex,
                    param_names=param_names,
                )
            )
            return fn

        return decorator

    def resolve(self, path: str) -> Tuple[PageRoute, Dict[str, str]]:
        """Match ``path`` to a registered ``PageRoute`` and extract URL params."""
        clean = path.split("?", 1)[0] or "/"
        for route in self._routes:
            m = route.regex.match(clean)
            if m is not None:
                return route, m.groupdict()
        raise RouteNotFoundError(f"No page registered for {path!r}")

    def dispatch(self, path: str) -> Any:
        """Resolve ``path`` and invoke its handler with extracted params."""
        route, params = self.resolve(path)
        return route.handler(**params)

    def nav_links(self) -> List[Dict[str, str]]:
        """Return static navigation links for sidebar/header rendering."""
        return [
            {"path": r.path, "title": r.title}
            for r in self._routes
            if not r.param_names
        ]


def main() -> int:
    web = WebRouter()

    @web.page("/", title="Home")
    def home() -> str:
        return "<h1>Home</h1>"

    @web.page("/settings", title="Settings")
    def settings() -> str:
        return "<h1>Settings</h1>"

    @web.page("/users/{user_id}")
    def user_profile(user_id: str) -> str:
        return f"<h1>User {user_id}</h1>"

    assert web.dispatch("/") == "<h1>Home</h1>"
    assert web.dispatch("/settings?tab=general") == "<h1>Settings</h1>"
    assert web.dispatch("/users/42") == "<h1>User 42</h1>"

    links = web.nav_links()
    assert [l["path"] for l in links] == ["/", "/settings"]

    not_found = False
    try:
        web.dispatch("/missing")
    except RouteNotFoundError:
        not_found = True
    assert not_found

    print("WHISP-481_WEB_ROUTER_PASS: static, parameterized, nav, and 404 routing verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
