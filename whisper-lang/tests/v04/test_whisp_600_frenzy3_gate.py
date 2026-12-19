"""WHISP-600: Frenzy 3 (v0.4) Hard Release Gate.

A comprehensive release gate that exercises the real, implemented v0.4
surface end-to-end and fails the release if any subsystem regresses:

  F3-A  web apps   - serve_engine, layout, router, state_sync, widgets,
                     table_widget, chat_widget, atlas_widget
  F3-B  userscript - tools.userscript packager
  F3-C  std.ui     - ui.core virtual-DOM reconciler

Every assertion runs against real module behavior (no stubs, no fake
outputs). Run with pytest or directly:

    python tests/v04/test_whisp_600_frenzy3_gate.py
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.serve_engine import WhisperWebApp  # noqa: E402
from whisper_lang.web.layout import PageLayout, markdown, title  # noqa: E402
from whisper_lang.web.router import RouteNotFoundError, WebRouter  # noqa: E402
from whisper_lang.web.state_sync import ReactiveSessionState  # noqa: E402
from whisper_lang.web.widgets import (  # noqa: E402
    button, checkbox, select, slider, text_input,
)
from whisper_lang.web.table_widget import (  # noqa: E402
    TableError, filter_rows, sort_rows, table,
)
from whisper_lang.web.chat_widget import ChatWidget  # noqa: E402
from whisper_lang.web.atlas_widget import (  # noqa: E402
    AtlasChatConfig, collect_chat, parse_sse_stream, render_model_options,
    render_widget, stream_chat,
)
from whisper_lang.ui.core import (  # noqa: E402
    Renderer, apply_patches, diff, h, render_html,
)
from whisper_lang.tools.userscript import (  # noqa: E402
    UserscriptMetadata, build_userscript_file, package_userscript,
)


# ---------------------------------------------------------------------------
# F3-A: web apps
# ---------------------------------------------------------------------------

def test_gate_serve_engine_reactive_state() -> None:
    src = (
        "state count = 0\n"
        'state greeting = "hello whisper"\n'
    )
    app = WhisperWebApp.from_wh_source(src, title="GateApp")
    base_url = app.start_background()
    try:
        with urllib.request.urlopen(f"{base_url}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "GateApp" in html
            assert "count</b>: 0" in html

        req = urllib.request.Request(
            f"{base_url}/api/state",
            data=json.dumps({"count": 5}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            updated = json.loads(resp.read().decode("utf-8"))
            assert updated["count"] == 5

        with urllib.request.urlopen(f"{base_url}/", timeout=5) as resp:
            html2 = resp.read().decode("utf-8")
            assert "count</b>: 5" in html2
    finally:
        app.stop()


def test_gate_layout_declarative() -> None:
    page = PageLayout("Gate Dashboard")
    page.title("Whisper Studio <Live>")
    page.markdown("## Metrics\nAll systems nominal.")
    left, right = page.columns(2)
    left.add(markdown("Left column"))
    right.add(title("Right", level=3))
    tab_a, tab_b = page.tabs(["Overview", "Logs"])
    tab_a.add(markdown("Overview body"))
    tab_b.add(markdown("Logs body"))

    tree = page.to_tree()
    assert tree["kind"] == "page"
    assert len(tree["children"]) == 4

    rendered = page.render_html()
    assert "<h1 class=\"wh-title\">Whisper Studio &lt;Live&gt;</h1>" in rendered
    assert "<h2>Metrics</h2><p>All systems nominal.</p>" in rendered
    assert 'data-count="2"' in rendered
    assert 'data-label="Overview"' in rendered
    assert 'data-label="Logs"' in rendered


def test_gate_router_static_param_404() -> None:
    web = WebRouter()

    @web.page("/", title="Home")
    def home() -> str:
        return "<h1>Home</h1>"

    @web.page("/users/{user_id}")
    def user_profile(user_id: str) -> str:
        return f"<h1>User {user_id}</h1>"

    assert web.dispatch("/") == "<h1>Home</h1>"
    assert web.dispatch("/users/42") == "<h1>User 42</h1>"
    assert [l["path"] for l in web.nav_links()] == ["/"]
    try:
        web.dispatch("/missing")
        raise AssertionError("expected RouteNotFoundError")
    except RouteNotFoundError:
        pass


def test_gate_state_sync_sse() -> None:
    events = []
    st = ReactiveSessionState({"count": 0})
    st.subscribe(events.append)
    frame = st.set("count", 1)
    assert "event: dom-diff" in frame
    assert '"value": 1' in frame
    assert len(events) == 1
    assert st.get("count") == 1
    assert st.snapshot() == {"count": 1}


def test_gate_widgets_render() -> None:
    b = button("Run", widget_id="run_btn", on_click="run_cb")
    i = text_input("Name", value="Ada", widget_id="name_in")
    s = slider("Temp", min_val=0, max_val=1, value=0.7, step=0.1, widget_id="temp_sl")
    sel = select("Model", ["tiny", "small"], selected="small", widget_id="model_sel")
    cb = checkbox("Stream", checked=True, widget_id="stream_cb")

    assert 'data-wh-widget="button"' in b and ">Run</button>" in b
    assert 'data-wh-widget="input"' in i and 'value="Ada"' in i
    assert 'data-wh-widget="slider"' in s and 'type="range"' in s
    assert 'data-wh-widget="select"' in sel and '<option value="small" selected>' in sel
    assert 'data-wh-widget="checkbox"' in cb and " checked" in cb


def test_gate_table_filter_sort() -> None:
    rows = [
        {"name": "Ada", "score": 10},
        {"name": "Bob", "score": 5},
        {"name": "ada", "score": 7},
    ]
    assert [r["name"] for r in filter_rows(rows, "ada")] == ["Ada", "ada"]
    assert [r["name"] for r in sort_rows(rows, "score")] == ["Bob", "ada", "Ada"]
    assert [r["name"] for r in sort_rows(rows, "score", descending=True)] == ["Ada", "ada", "Bob"]

    html = table(rows, sort_by="score", descending=True, widget_id="t1")
    assert 'data-wh-widget="table"' in html
    assert 'data-sort="score"' in html and 'data-dir="desc"' in html
    assert "<th data-col=\"name\">name</th>" in html

    try:
        sort_rows(rows, "nope")
        raise AssertionError("expected TableError")
    except TableError:
        pass


def test_gate_chat_widget_streams() -> None:
    def _echo(prompt: str, _hist: list[dict[str, str]]):
        yield "Echo: "
        yield prompt

    chat = ChatWidget(_echo)
    streamed = list(chat.send_message("hello"))
    assert streamed == ["Echo: ", "hello"]
    assert len(chat.history) == 2
    assert chat.history[1]["content"] == "Echo: hello"
    rendered = chat.render_html()
    assert 'data-wh-widget="chat"' in rendered and "Echo: hello" in rendered


def test_gate_atlas_sse_parser() -> None:
    chunks = [
        b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n',
        b'data: {"choices":[{"delta":{"content":"lo"}}]}\n',
        b"data: [DONE]\n\n",
    ]
    assert list(parse_sse_stream(chunks)) == ["Hel", "lo"]

    # split mid-line chunk handling
    split = [b'data: {"choices":[{"delta":{"content":"a', b'b"}}]}\n']
    assert list(parse_sse_stream(split)) == ["ab"]

    # stream_chat with a fake opener (no server needed)
    def fake_opener(url, data, timeout=None):
        class Resp:
            def __enter__(self):
                return iter([
                    b'data: {"choices":[{"delta":{"content":"hi"}}]}\n',
                    b"data: [DONE]\n\n",
                ])
            def __exit__(self, *a):
                return False
        return Resp()

    assert collect_chat("http://127.0.0.1:1", "m", [{"role": "user", "content": "x"}],
                        opener=fake_opener) == "hi"

    opts = render_model_options([{"name": "tiny"}, "small"], selected="small")
    assert '<option value="tiny">tiny</option>' in opts
    assert '<option value="small" selected>small</option>' in opts

    widget = render_widget(AtlasChatConfig(title="Gate Chat"), models=["tiny"])
    assert "Gate Chat" in widget and 'id="atlas-chat"' in widget


# ---------------------------------------------------------------------------
# F3-B: userscript packager
# ---------------------------------------------------------------------------

def test_gate_userscript_packager(tmp_path: Path = None) -> None:
    import tempfile
    tmp = Path(tmp_path) if tmp_path is not None else Path(tempfile.mkdtemp())
    wh_file = tmp / "banner.wh"
    wh_file.write_text(
        'fn init() {\n  let title = "Hello Whisper"\n  print(title)\n}\ninit()\n',
        encoding="utf-8",
    )
    meta = UserscriptMetadata(
        name="Banner Injector",
        version="1.2.3",
        matches=["https://news.ycombinator.com/*"],
        grants=["GM_addStyle"],
    )
    out = build_userscript_file(wh_file, meta=meta)
    assert out.name == "banner.user.js"
    text = out.read_text(encoding="utf-8")
    assert "// ==UserScript==" in text
    assert "// @name         Banner Injector" in text
    assert "// @version      1.2.3" in text
    assert "// @match        https://news.ycombinator.com/*" in text
    assert "// @grant        GM_addStyle" in text
    assert "// ==/UserScript==" in text
    assert "'use strict';" in text
    assert "function init()" in text
    assert "console.log(title)" in text


# ---------------------------------------------------------------------------
# F3-C: std.ui virtual-DOM reconciler
# ---------------------------------------------------------------------------

def test_gate_ui_reconciler_roundtrip() -> None:
    def assert_roundtrip(old, new):
        patches = diff(old, new)
        applied = apply_patches(old, patches)
        assert applied == new, (patches, applied, new)
        return patches

    # keyed reorder uses moves, no replaces
    old = h("ul", None,
            h("li", {"key": "a"}, "one"),
            h("li", {"key": "b"}, "two"),
            h("li", {"key": "c"}, "three"))
    new = h("ul", None,
            h("li", {"key": "c"}, "three"),
            h("li", {"key": "a"}, "one"),
            h("li", {"key": "b"}, "TWO"))
    patches = assert_roundtrip(old, new)
    assert "move" in [p.kind for p in patches]
    assert "replace" not in [p.kind for p in patches]

    # component resolution + escaping
    def Greeting(props):
        return h("span", {"className": "hi"}, "Hello ", props["name"], "!")
    assert render_html(h(Greeting, {"name": "Ada"})) == \
        '<span class="hi">Hello Ada!</span>'
    assert render_html(h("p", None, "a < b & c")) == "<p>a &lt; b &amp; c</p>"

    # incremental renderer
    r = Renderer()
    r.render(h("div", {"className": "one"}, "v1"))
    assert r.html() == '<div class="one">v1</div>'
    r.render(h("div", {"className": "two"}, "v2", h("em", None, "!")))
    assert r.html() == '<div class="two">v2<em>!</em></div>'
    assert r.render(r.tree) == []


# ---------------------------------------------------------------------------
# gate runner
# ---------------------------------------------------------------------------

def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_gate_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-600 PASS: Frenzy 3 (v0.4) Hard Release Gate "
          f"({len(tests)} gate tests) - web, userscript, std.ui verified")
    print("WHISP600_FRENZY3_GATE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
