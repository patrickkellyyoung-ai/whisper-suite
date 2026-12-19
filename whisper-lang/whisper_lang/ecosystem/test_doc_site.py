"""WHISP2-129-R2 tests: doc_site indexing, search ranking, and live HTTP serving."""
import json
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ecosystem import doc_site as ds  # noqa: E402

DOCS = ROOT / "docs"
PASS_TOKEN = "DOC SITE PASS"


def test_real_docs_are_indexed():
    idx = ds.build_index(DOCS)
    assert len(idx.docs) >= 10, len(idx.docs)
    assert "REFERENCE" in idx.docs and "SPEC" in idx.docs
    assert idx.n > len(idx.docs)  # more than one section per document on average


def test_headings_inside_code_fences_are_ignored():
    text = "# Top\nintro\n```\n# not a heading\n```\n## Real\nbody"
    secs = ds.split_sections("d", text)
    titles = [s.title for s in secs]
    assert titles == ["Top", "Real"], titles
    assert "# not a heading" in secs[0].body


def test_search_finds_known_term_in_expected_doc():
    idx = ds.build_index(DOCS)
    hits = idx.search("installation invocation")
    assert hits, "no results for 'installation invocation'"
    assert hits[0]["doc"] == "REFERENCE", hits[0]
    assert hits[0]["anchor"] == "installation-and-invocation", hits[0]
    snip = hits[0]["snippet"].lower()
    assert "installation" in snip or "invocation" in snip, hits[0]["snippet"]


def test_search_ignores_stopwords_and_empty_query():
    idx = ds.build_index(DOCS)
    assert idx.search("") == []
    assert idx.search("the of and") == []
    assert idx.search("zzqqxxnotaword") == []


def test_search_ranking_is_deterministic_and_limited():
    idx = ds.build_index(DOCS)
    a = idx.search("whisper", limit=5)
    b = idx.search("whisper", limit=5)
    assert a == b and len(a) == 5
    scores = [r["score"] for r in a]
    assert scores == sorted(scores, reverse=True)


def test_render_doc_escapes_html():
    idx = ds.DocIndex(docs={"x": "<script>alert(1)</script>"})
    page = ds.render_doc(idx, "x")
    assert page is not None
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert ds.render_doc(idx, "missing") is None


def test_live_server_routes():
    idx = ds.build_index(DOCS)
    srv = ds.serve(idx, port=0)
    port = srv.server_port
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(base + "/") as r:
            body = r.read().decode()
            assert r.status == 200 and "Whisper Lang documentation" in body
        with urllib.request.urlopen(base + "/doc/REFERENCE") as r:
            assert r.status == 200 and "Installation" in r.read().decode()
        with urllib.request.urlopen(base + "/search?q=installation") as r:
            payload = json.loads(r.read().decode())
            assert payload["query"] == "installation"
            assert payload["results"] and payload["results"][0]["doc"]
        try:
            urllib.request.urlopen(base + "/doc/does-not-exist")
        except urllib.error.HTTPError as e:
            assert e.code == 404
        else:
            raise AssertionError("missing doc must return 404")
    finally:
        srv.shutdown()
        srv.server_close()


def test_missing_docs_dir_raises():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            ds.build_index(Path(tmp) / "nope")
        except FileNotFoundError:
            return
        raise AssertionError("expected FileNotFoundError")


def test_cli_search_outputs_json(capsys=None):
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = ds.main(["--docs", str(DOCS), "--search", "installation"])
    assert rc == 0
    data = json.loads(buf.getvalue())
    assert data and data[0]["doc"] == "REFERENCE"


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"ok   {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"ERR  {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    if failed:
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
