"""Offline RSS/Atom parsing and real bounded loopback HTTP fetching."""
import sys
from pathlib import Path
from urllib.error import HTTPError

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from whisper_lang.stdlib.mock_http import MockHTTP, Response
from whisper_lang.stdlib.rss_lib import FeedError, fetch_feed, parse_feed

RSS = b'''<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0"><channel><title>News &amp; Code</title><link>/news</link>
<description>Briefing</description><item><title>One</title><link>/one</link>
<guid>stable-id</guid><description><![CDATA[<b>real</b> news]]></description>
<author>Editor</author><pubDate>Sat, 12 Dec 2026 12:00:00 GMT</pubDate></item>
<item><title>Two</title></item></channel></rss>'''


def test_rss_optional_fields_cdata_and_relative_links():
    feed = parse_feed(RSS, base_url="https://example.org/feed")
    assert feed.title == "News & Code" and feed.format == "rss"
    assert feed.link == "https://example.org/news"
    assert feed.entries[0].link == "https://example.org/one"
    assert feed.entries[0].id == "stable-id"
    assert feed.entries[0].summary == "<b>real</b> news"
    assert feed.entries[0].published.endswith("GMT")
    assert feed.entries[1].link == "" and feed.entries[1].author == ""


def test_atom_namespaces_xml_base_author_and_alternate_links():
    feed = parse_feed('''<feed xmlns="http://www.w3.org/2005/Atom" xml:base="https://example.org/base/">
    <title>Atom</title><author><name>Shared</name></author>
    <link rel="self" href="feed"/><link href="home"/>
    <entry xml:base="posts/"><title>Entry</title><id>urn:1</id>
    <link rel="self" href="entry.xml"/><link href="first"/>
    <content type="xhtml"><div xmlns="http://www.w3.org/1999/xhtml">Real <b>text</b></div></content>
    <updated>2026-12-13T00:00:00Z</updated></entry></feed>''')
    assert feed.format == "atom" and feed.link == "https://example.org/base/home"
    entry = feed.entries[0]
    assert entry.link == "https://example.org/base/posts/first"
    assert entry.author == "Shared" and entry.summary == "Real text"
    assert entry.published == "2026-12-13T00:00:00Z"


@pytest.mark.parametrize("source", [
    b"<broken", b"<html/>", b'<rss version="2.0"/>', b'\xff',
    b'<!DOCTYPE rss [<!ENTITY x "expanded">]><rss version="2.0"/>',
])
def test_invalid_or_entity_feeds_are_errors(source):
    with pytest.raises(FeedError):
        parse_feed(source)


def test_limits_and_real_network_responses():
    with MockHTTP().route("GET", "/feed", Response(RSS)) as server:
        feed = fetch_feed(server.url + "/feed")
        assert len(feed.entries) == 2 and feed.entries[0].link == server.url + "/one"
        with pytest.raises(FeedError, match="byte limit"):
            fetch_feed(server.url + "/feed", max_bytes=30)
        with pytest.raises(HTTPError) as exc:
            fetch_feed(server.url + "/missing")
        exc.value.close()
        assert exc.value.code == 404
    with pytest.raises(FeedError, match="item limit"):
        parse_feed(RSS, max_items=1)
    with pytest.raises(FeedError):
        fetch_feed("file:///feed.xml")
    with pytest.raises(FeedError):
        parse_feed(RSS, max_bytes=0)


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-571 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
