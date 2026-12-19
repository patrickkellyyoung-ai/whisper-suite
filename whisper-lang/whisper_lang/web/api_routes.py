"""JSON REST route registry for Whisper web apps (WHISP-482).

The registry is deliberately independent of an HTTP server: ``dispatch`` is
the single request boundary used by servers and tests alike. Route handlers
receive an :class:`APIRequest`; returned Python JSON values are encoded into
an :class:`APIResponse`. Paths support ``{parameter}`` segments like the page
router, while query strings are parsed separately from route matching.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Pattern
from urllib.parse import parse_qs, urlsplit

__all__ = [
    "APIError", "APIRequest", "APIResponse", "APIRoute", "APIRouter",
    "WebAPI", "api_response",
]


class APIError(ValueError):
    """Raised when a route declaration or API request is invalid."""


@dataclass(frozen=True)
class APIRequest:
    """Normalized request data delivered to an API handler."""

    method: str
    path: str
    params: Mapping[str, str] = field(default_factory=dict)
    query: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    body: Any = None
    headers: Mapping[str, str] = field(default_factory=dict)

    def query_one(self, name: str, default: str | None = None) -> str | None:
        """Return the first query value, or ``default`` if absent."""
        values = self.query.get(name, ())
        return values[0] if values else default


@dataclass(frozen=True)
class APIResponse:
    """HTTP-ready JSON response; ``body`` is the serialized JSON text."""

    status: int
    body: str
    headers: Mapping[str, str] = field(default_factory=dict)

    def json(self) -> Any:
        """Decode the response payload back to its JSON value."""
        return json.loads(self.body)


@dataclass(frozen=True)
class APIRoute:
    path: str
    methods: frozenset[str]
    handler: Callable[[APIRequest], Any]
    regex: Pattern[str]
    param_names: tuple[str, ...]


def _compile_path(path: str) -> tuple[Pattern[str], tuple[str, ...]]:
    if not isinstance(path, str) or not path.startswith("/") or "?" in path or "#" in path:
        raise APIError("API route path must be an absolute path without query or fragment")
    names: list[str] = []
    pieces: list[str] = []
    segments = path.strip("/").split("/") if path != "/" else []
    for segment in segments:
        if segment.startswith("{") and segment.endswith("}"):
            name = segment[1:-1]
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise APIError(f"invalid route parameter {name!r}")
            if name in names:
                raise APIError(f"duplicate route parameter {name!r}")
            names.append(name)
            pieces.append(f"(?P<{name}>[^/]+)")
        elif "{" in segment or "}" in segment:
            raise APIError(f"route parameters must occupy a full path segment: {segment!r}")
        else:
            pieces.append(re.escape(segment))
    pattern = "^/" + "/".join(pieces) + "$" if pieces else "^/$"
    return re.compile(pattern), tuple(names)


def api_response(body: Any, status: int = 200, *, headers: Mapping[str, str] | None = None) -> APIResponse:
    """Build a JSON response while enforcing HTTP status and JSON validity."""
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
        raise APIError("response status must be an integer from 100 through 599")
    try:
        encoded = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise APIError(f"API response is not JSON serializable: {exc}") from exc
    result_headers = {str(k): str(v) for k, v in (headers or {}).items()}
    if any("\r" in k or "\n" in k or "\r" in v or "\n" in v for k, v in result_headers.items()):
        raise APIError("response headers cannot contain line breaks")
    result_headers.setdefault("Content-Type", "application/json; charset=utf-8")
    return APIResponse(status, encoded, result_headers)


class APIRouter:
    """Register and dispatch JSON routes alongside a web app's page routes.

    Example::

        web_api = APIRouter()

        @web_api.api("/api/items", methods=("GET", "POST"))
        def items(request):
            return {"items": request.body or []}

        response = web_api.dispatch("GET", "/api/items")

    ``WebAPI`` is provided as a readable alias for apps that name their
    combined page/API facade ``web``.
    """

    def __init__(self) -> None:
        self._routes: list[APIRoute] = []

    @property
    def routes(self) -> tuple[APIRoute, ...]:
        """Registered routes in declaration order."""
        return tuple(self._routes)

    def has_path(self, target: str) -> bool:
        """Whether any API declaration matches the path in an HTTP target."""
        path = urlsplit(str(target)).path or "/"
        return any(route.regex.fullmatch(path) for route in self._routes)

    def api(
        self,
        path: str,
        *,
        methods: Iterable[str] = ("GET",),
    ) -> Callable[[Callable[[APIRequest], Any]], Callable[[APIRequest], Any]]:
        """Decorator registering a handler for one or more HTTP methods."""
        regex, params = _compile_path(path)
        normalized = frozenset(str(method).upper() for method in methods)
        if not normalized or any(not re.fullmatch(r"[A-Z]{1,16}", m) for m in normalized):
            raise APIError("at least one valid HTTP method is required")

        def decorator(handler: Callable[[APIRequest], Any]) -> Callable[[APIRequest], Any]:
            if not callable(handler):
                raise APIError("API route handler must be callable")
            for existing in self._routes:
                if existing.path == path and existing.methods & normalized:
                    overlap = ", ".join(sorted(existing.methods & normalized))
                    raise APIError(f"duplicate API route {path!r} for {overlap}")
            self._routes.append(APIRoute(path, normalized, handler, regex, params))
            return handler

        return decorator

    def dispatch(
        self,
        method: str,
        target: str,
        *,
        body: Any = None,
        headers: Mapping[str, str] | None = None,
    ) -> APIResponse:
        """Resolve and invoke a route, returning JSON 404/405/error responses.

        ``body`` may be a decoded value, UTF-8 bytes, or JSON text. Invalid
        JSON produces 400; handler exceptions become a generic 500 response
        without exposing tracebacks or implementation details.
        """
        verb = str(method).upper()
        split = urlsplit(str(target))
        path = split.path or "/"
        if not path.startswith("/"):
            return api_response({"error": "invalid_path"}, 400)
        request_headers = {str(k): str(v) for k, v in (headers or {}).items()}
        decoded_body = body
        if isinstance(body, bytes):
            try:
                decoded_body = body.decode("utf-8")
            except UnicodeDecodeError:
                return api_response({"error": "invalid_json", "message": "request body must be UTF-8 JSON"}, 400)
        if isinstance(decoded_body, str):
            if decoded_body.strip():
                try:
                    decoded_body = json.loads(decoded_body, parse_constant=_reject_constant)
                except (json.JSONDecodeError, ValueError):
                    return api_response({"error": "invalid_json", "message": "request body must contain valid JSON"}, 400)
            else:
                decoded_body = None
        matches: list[tuple[APIRoute, dict[str, str]]] = []
        for route in self._routes:
            match = route.regex.fullmatch(path)
            if match:
                matches.append((route, match.groupdict()))
        if not matches:
            return api_response({"error": "not_found"}, 404)
        route_data = next(((route, params) for route, params in matches if verb in route.methods), None)
        if route_data is None:
            allowed = sorted({m for route, _ in matches for m in route.methods})
            return api_response({"error": "method_not_allowed", "allowed": allowed}, 405,
                                headers={"Allow": ", ".join(allowed)})
        route, params = route_data
        request = APIRequest(
            method=verb,
            path=path,
            params=params,
            query={key: tuple(values) for key, values in parse_qs(split.query, keep_blank_values=True).items()},
            body=decoded_body,
            headers=request_headers,
        )
        try:
            result = route.handler(request)
            if isinstance(result, APIResponse):
                return result
            if isinstance(result, tuple) and len(result) in (2, 3) and isinstance(result[0], int):
                status, response_body = result[:2]
                response_headers = result[2] if len(result) == 3 else None
                return api_response(response_body, status, headers=response_headers)
            return api_response(result)
        except APIError as exc:
            return api_response({"error": "invalid_response", "message": str(exc)}, 500)
        except Exception:
            return api_response({"error": "internal_error"}, 500)


WebAPI = APIRouter


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant {value}")


def main() -> int:
    """Run a real in-process smoke of parameterized CRUD-style endpoints."""
    api = APIRouter()
    records = {"7": {"id": 7, "name": "Ada"}}

    @api.api("/api/items", methods=("GET", "POST"))
    def collection(request: APIRequest) -> Any:
        if request.method == "POST":
            if not isinstance(request.body, dict) or "name" not in request.body:
                return 422, {"error": "name_required"}
            item_id = str(max((int(key) for key in records), default=0) + 1)
            records[item_id] = {"id": int(item_id), **request.body}
            return 201, records[item_id]
        return {"items": list(records.values()), "limit": request.query_one("limit")}

    @api.api("/api/items/{item_id}", methods=("GET", "DELETE"))
    def item(request: APIRequest) -> Any:
        item_id = request.params["item_id"]
        if request.method == "DELETE":
            return (204, None) if records.pop(item_id, None) else (404, {"error": "not_found"})
        return records.get(item_id, {"error": "not_found"})

    created = api.dispatch("POST", "/api/items", body={"name": "Grace"})
    fetched = api.dispatch("GET", "/api/items/8")
    if created.status != 201 or fetched.json() != {"id": 8, "name": "Grace"}:
        return 1
    print("WHISP_482_API_ROUTES_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
