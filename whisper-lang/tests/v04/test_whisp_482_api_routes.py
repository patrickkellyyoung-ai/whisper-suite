"""WHISP-482 JSON route registry acceptance tests."""
from __future__ import annotations

import sys
import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.api_routes import APIError, APIRequest, APIResponse, APIRouter, WebAPI, api_response
from whisper_lang.web.serve_engine import WhisperWebApp


def test_rest_collection_item_routes_and_query_params():
    api = APIRouter()
    records = {"1": {"id": 1, "name": "Ada"}}

    @api.api("/api/items", methods=("GET", "POST"))
    def collection(request: APIRequest):
        if request.method == "POST":
            item_id = str(max(map(int, records), default=0) + 1)
            records[item_id] = {"id": int(item_id), **request.body}
            return 201, records[item_id]
        return {"items": list(records.values()), "limit": request.query_one("limit")}

    @api.api("/api/items/{item_id}", methods=("GET", "DELETE"))
    def item(request: APIRequest):
        key = request.params["item_id"]
        if request.method == "DELETE":
            return (204, None) if records.pop(key, None) else (404, {"error": "not_found"})
        return records.get(key, {"error": "not_found"})

    assert api.dispatch("GET", "/api/items?limit=2&limit=3").json() == {
        "items": [{"id": 1, "name": "Ada"}], "limit": "2"
    }
    created = api.dispatch("POST", "/api/items", body=b'{"name":"Grace"}')
    assert created.status == 201 and created.json() == {"id": 2, "name": "Grace"}
    assert created.headers["Content-Type"].startswith("application/json")
    assert api.dispatch("GET", "/api/items/2").json() == {"id": 2, "name": "Grace"}
    assert api.dispatch("DELETE", "/api/items/2").status == 204


def test_not_found_method_not_allowed_and_allow_header():
    api = WebAPI()

    @api.api("/api/health", methods=("GET", "HEAD"))
    def health(_request):
        return {"ok": True}

    missing = api.dispatch("GET", "/missing")
    wrong_method = api.dispatch("POST", "/api/health")
    assert (missing.status, missing.json()) == (404, {"error": "not_found"})
    assert wrong_method.status == 405
    assert wrong_method.headers["Allow"] == "GET, HEAD"
    assert wrong_method.json()["allowed"] == ["GET", "HEAD"]


@pytest.mark.parametrize("body", [b"\xff", "{bad", "NaN"])
def test_invalid_request_json_is_a_400(body):
    api = APIRouter()

    @api.api("/api/data", methods=("POST",))
    def post(_request):
        return {"ok": True}

    response = api.dispatch("POST", "/api/data", body=body)
    assert response.status == 400
    assert response.json()["error"] == "invalid_json"


def test_path_declarations_duplicates_and_parameterized_routes():
    api = APIRouter()
    with pytest.raises(APIError, match="absolute path"):
        api.api("items")
    with pytest.raises(APIError, match="full path segment"):
        api.api("/items/{id}-suffix")

    @api.api("/users/{user_id}/posts/{post_id}")
    def post(request):
        return request.params

    assert api.dispatch("GET", "/users/u7/posts/p9").json() == {"user_id": "u7", "post_id": "p9"}
    api.api("/same", methods=("GET",))(lambda _request: {})
    with pytest.raises(APIError, match="duplicate"):
        api.api("/same", methods=("GET",))(lambda _request: {})


def test_handler_errors_and_json_response_validation():
    api = APIRouter()

    @api.api("/explode")
    def explode(_request):
        raise RuntimeError("private internal details")

    response = api.dispatch("GET", "/explode")
    assert response.status == 500
    assert response.json() == {"error": "internal_error"}
    assert "private" not in response.body
    with pytest.raises(APIError, match="serializable"):
        api_response(object())
    with pytest.raises(APIError, match="status"):
        api_response({}, 99)
    assert isinstance(response, APIResponse)


def test_json_api_runs_on_same_http_server_as_html_page():
    app = WhisperWebApp(title="Catalog")

    @app.route("/", "GET")
    def home(_state, _request):
        return 200, "text/html; charset=utf-8", "<h1>Catalog</h1>"

    @app.api("/api/items/{item_id}", methods=("PUT",))
    def item(request):
        if request.method == "PUT":
            return 200, {"id": request.params["item_id"], "value": request.body["value"]}
        return {"id": request.params["item_id"]}

    base = app.start_background()
    try:
        with urllib.request.urlopen(base + "/") as response:
            assert response.headers.get_content_type() == "text/html"
            assert response.read() == b"<h1>Catalog</h1>"
        request = urllib.request.Request(
            base + "/api/items/42", data=json.dumps({"value": "ok"}).encode(),
            headers={"Content-Type": "application/json"}, method="PUT",
        )
        with urllib.request.urlopen(request) as response:
            assert response.headers.get_content_type() == "application/json"
            assert json.loads(response.read()) == {"id": "42", "value": "ok"}
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(base + "/api/items/42")
        assert error.value.code == 405
        assert error.value.headers["Allow"] == "PUT"
    finally:
        app.stop()


def main() -> int:
    code = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if code == 0:
        print("WHISP_482_API_ROUTES_PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
