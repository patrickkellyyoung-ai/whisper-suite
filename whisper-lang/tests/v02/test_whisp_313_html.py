"""WHISP-313 acceptance: tags/links/text extracted from real HTML fixtures."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.html_lib import (  # noqa: E402
    HtmlError, escape, extract_links, extract_metadata, extract_tables,
    extract_text, parse,
)

FIXTURE = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="description" content="A test page &amp; fixture">
  <meta property="og:title" content="Fixture &quot;Page&quot;">
  <title>Fixture &amp; Page</title>
  <style>body { color: red; }</style>
</head>
<body>
  <h1>Hello <b>World</b></h1>
  <script>var secret = "not visible";</script>
  <p>See <a href="https://example.com/docs?a=1&amp;b=2">the docs</a>
     and <a href="/local">local &lt;link&gt;</a> or
     <a name="anchor-only">no href</a>.</p>
  <table>
    <tr><th>Name</th><th>Qty</th></tr>
    <tr><td>apples</td><td> 3 </td></tr>
    <tr><td>pears &amp; plums</td><td>5</td></tr>
  </table>
  <table><tr><td>only</td></tr></table>
  <img src="x.png" alt="pic">
  <p>Unclosed paragraph
</body>
</html>
"""


def test_escape_is_safe_and_ordered():
    assert escape('<script>alert("x")</script>') == \
        "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;"
    assert escape("a & b") == "a &amp; b"  # & escaped before < > entities form
    assert escape("it's", quote=True) == "it&#x27;s"
    assert escape("it's", quote=False) == "it's"
    assert escape(42) == "42"


def test_extract_text_excludes_script_and_style():
    text = extract_text(FIXTURE)
    assert "Hello World" in text
    assert "not visible" not in text and "color: red" not in text
    assert "pears & plums" in text  # entities decoded
    assert "Unclosed paragraph" in text  # forgiving EOF close


def test_extract_links():
    links = extract_links(FIXTURE)
    assert links[0] == {"href": "https://example.com/docs?a=1&b=2", "text": "the docs"}
    assert links[1]["href"] == "/local" and links[1]["text"] == "local <link>"
    assert links[2] == {"href": "", "text": "no href"}


def test_extract_tables():
    tables = extract_tables(FIXTURE)
    assert tables[0] == [["Name", "Qty"], ["apples", "3"], ["pears & plums", "5"]]
    assert tables[1] == [["only"]]


def test_extract_metadata():
    meta = extract_metadata(FIXTURE)
    assert meta["title"] == "Fixture & Page"
    assert meta["charset"] == "utf-8"
    assert meta["meta"]["description"] == "A test page & fixture"
    assert meta["meta"]["og:title"] == 'Fixture "Page"'


def test_dom_tree_and_malformed_markup():
    root = parse(FIXTURE)
    assert root.tag == "[document]"
    h1s = root.find_all("h1")
    assert len(h1s) == 1 and h1s[0].text_content() == "Hello World"
    img = root.find("img")
    assert img is not None and img.attrs["src"] == "x.png" and img.children == []
    # Stray end tags + nested unclosed inline tags don't crash the parser.
    messy = parse("<div><p>one<b>two</div></span><p>three")
    assert "onetwo" in messy.text_content() and "three" in messy.text_content()
    with pytest.raises(HtmlError):
        parse(b"<p>bytes</p>")  # type: ignore[arg-type]


def test_roundtrip_escape_then_parse():
    dangerous = '<a href="x">click</a>'
    rendered = parse(f"<p>{escape(dangerous)}</p>")
    assert extract_text(f"<p>{escape(dangerous)}</p>") == dangerous
    assert rendered.find("a") is None  # escaped markup stays text, not a tag


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: links/text/tables/metadata extracted; escaping safe; malformed HTML tolerated")
        print("WHISP-313 PASS: std.html safe HTML escaper & lightweight DOM/tag parser")
    raise SystemExit(rc)
