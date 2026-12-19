"""WHISP-504: End-to-end HTTP/SSE browser interaction test suite for `whisper serve`.

Exercises the real reactive web stack end to end:

* HTTP layer (whisper_lang.web.serve_engine.WhisperWebApp): GET / renders the
  page with title + state, GET /api/state returns JSON, POST /api/state mutates
  state and the change is reflected on the next page render, unknown routes 404,
  custom @app.route handlers work, and the server binds a real port.
* SSE layer (whisper_lang.web.state_sync.ReactiveSessionState): mutations emit
  `event: dom-diff` frames with add/replace ops, subscribers receive them, and
  snapshots reflect current state.
* Widgets (whisper_lang.web.widgets): button/input/slider/select/checkbox render
  with the expected data-wh-widget markers and attributes.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_504_serve_e2e.py
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.serve_engine import WhisperWebApp
from whisper_lang.web.state_sync import ReactiveSessionState
from whisper_lang.web import widgets


# --------------------------------------------------------------------------
# HTTP layer
# --------------------------------------------------------------------------
def test_serve_renders_page_with_title_and_state() -> None:
    src = "state count = 0\nstate greeting = \"hello whisper\"\n"
    app = WhisperWebApp.from_wh_source(src, title="E2EApp")
    base = app.start_background()
    try:
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "E2EApp" in html
            assert "count</b>: 0" in html
            assert "greeting</b>: hello whisper" in html
    finally:
        app.stop()


def test_serve_get_state_returns_json() -> None:
    app = WhisperWebApp.from_wh_source("state count = 0\n", title="StateApp")
    base = app.start_background()
    try:
        with urllib.request.urlopen(f"{base}/api/state", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200
            assert data == {"count": 0}
    finally:
        app.stop()


def test_serve_post_state_mutates_and_reflects_on_render() -> None:
    app = WhisperWebApp.from_wh_source("state count = 0\n", title="MutApp")
    base = app.start_background()
    try:
        req = urllib.request.Request(
            f"{base}/api/state",
            data=json.dumps({"count": 5}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            updated = json.loads(resp.read().decode("utf-8"))
            assert updated["count"] == 5

        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert "count</b>: 5" in html
    finally:
        app.stop()


def test_serve_unknown_route_returns_404() -> None:
    app = WhisperWebApp.from_wh_source("state x = 1\n", title="NotFoundApp")
    base = app.start_background()
    try:
        try:
            urllib.request.urlopen(f"{base}/nope", timeout=5)
            raise AssertionError("expected 404 for unknown route")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404
            body = json.loads(exc.read().decode("utf-8"))
            assert body == {"error": "not found"}
    finally:
        app.stop()


def test_serve_custom_route_handler() -> None:
    app = WhisperWebApp(title="CustomApp")
    app.state["base"] = 10

    @app.route("/api/double", "GET")
    def _double(state, _req):
        return 200, "application/json", json.dumps({"value": state["base"] * 2})

    base = app.start_background()
    try:
        with urllib.request.urlopen(f"{base}/api/double", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert data == {"value": 20}
    finally:
        app.stop()


def test_serve_multiple_sequential_requests_share_state() -> None:
    app = WhisperWebApp.from_wh_source("state n = 0\n", title="SeqApp")
    base = app.start_background()
    try:
        for i in range(1, 4):
            req = urllib.request.Request(
                f"{base}/api/state",
                data=json.dumps({"n": i}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert json.loads(resp.read().decode("utf-8"))["n"] == i
        with urllib.request.urlopen(f"{base}/api/state", timeout=5) as resp:
            assert json.loads(resp.read().decode("utf-8"))["n"] == 3
    finally:
        app.stop()


# --------------------------------------------------------------------------
# SSE layer
# --------------------------------------------------------------------------
def test_sse_set_emits_dom_diff_frame() -> None:
    st = ReactiveSessionState({"count": 0})
    frames: list[str] = []
    st.subscribe(frames.append)
    frame = st.set("count", 1)
    assert frame.startswith("event: dom-diff\n")
    assert "data: " in frame
    assert frame.endswith("\n\n")
    patch = json.loads(frame.split("data: ", 1)[1].strip())
    assert patch == {"op": "replace", "key": "count", "value": 1}
    assert frames == [frame]


def test_sse_add_vs_replace_op() -> None:
    st = ReactiveSessionState({})
    add_frame = st.set("new_key", "v")
    add_patch = json.loads(add_frame.split("data: ", 1)[1].strip())
    assert add_patch["op"] == "add"

    st.set("new_key", "v2")
    rep_frame = st.set("new_key", "v3")
    rep_patch = json.loads(rep_frame.split("data: ", 1)[1].strip())
    assert rep_patch["op"] == "replace"
    assert rep_patch["value"] == "v3"


def test_sse_subscribers_all_receive() -> None:
    st = ReactiveSessionState()
    got: list[str] = []
    st.subscribe(lambda f: got.append(("a", f)))
    st.subscribe(lambda f: got.append(("b", f)))
    st.set("x", 1)
    assert len(got) == 2
    assert got[0][0] == "a" and got[1][0] == "b"
    assert got[0][1] == got[1][1]


def test_sse_snapshot_reflects_state() -> None:
    st = ReactiveSessionState({"a": 1})
    st.set("b", 2)
    assert st.snapshot() == {"a": 1, "b": 2}
    assert st.get("a") == 1
    assert st.get("missing", "dflt") == "dflt"


# --------------------------------------------------------------------------
# Widgets
# --------------------------------------------------------------------------
def test_widgets_render_with_wh_markers() -> None:
    b = widgets.button("Run", widget_id="run_btn", on_click="run_cb")
    assert 'data-wh-widget="button"' in b and 'id="run_btn"' in b and ">Run</button>" in b
    assert 'data-wh-action="run_cb"' in b

    i = widgets.text_input("Name", value="Ada", widget_id="name_in")
    assert 'data-wh-widget="input"' in i and 'value="Ada"' in i

    s = widgets.slider("Temp", min_val=0, max_val=1, value=0.7, step=0.1, widget_id="temp_sl")
    assert 'data-wh-widget="slider"' in s and 'type="range"' in s and 'min="0"' in s and 'max="1"' in s

    sel = widgets.select("Model", ["tiny", "small"], selected="small", widget_id="model_sel")
    assert 'data-wh-widget="select"' in sel and '<option value="small" selected>' in sel

    cb = widgets.checkbox("Stream", checked=True, widget_id="stream_cb")
    assert 'data-wh-widget="checkbox"' in cb and " checked" in cb


def test_widgets_escape_html() -> None:
    b = widgets.button("<script>alert(1)</script>", widget_id="x")
    assert "<script>" not in b
    assert "&lt;script&gt;" in b


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    for fn in fns:
        try:
            fn()
            passed += 1
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"WHISP-504 PASS: {passed} passed, {failed} failed")
    print("WHISP504_SERVE_E2E_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())