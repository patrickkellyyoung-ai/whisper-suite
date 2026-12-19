"""Bounded UTF-8 RSS 2.0 and Atom readers; dates remain lossless source text."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

ATOM = "{http://www.w3.org/2005/Atom}"
XML_BASE = "{http://www.w3.org/XML/1998/namespace}base"


class FeedError(ValueError):
    pass


@dataclass(frozen=True)
class Entry:
    title: str
    link: str
    id: str
    summary: str
    author: str
    published: str


@dataclass(frozen=True)
class Feed:
    title: str
    link: str
    description: str
    entries: tuple[Entry, ...]
    format: str


def _text(parent, name: str) -> str:
    child = parent.find(name)
    return "" if child is None else "".join(child.itertext()).strip()


def _link(parent, base: str) -> str:
    for link in parent.findall(ATOM + "link"):
        if link.get("rel", "alternate") == "alternate" and link.get("href"):
            return urljoin(urljoin(base, link.get(XML_BASE, "")), link.get("href"))
    return ""


def _limits(max_bytes: int, max_items: int):
    if type(max_bytes) is not int or max_bytes < 1:
        raise FeedError("max_bytes must be a positive integer")
    if type(max_items) is not int or max_items < 1:
        raise FeedError("max_items must be a positive integer")


def parse_feed(source: str | bytes, *, base_url: str = "", max_bytes: int = 2 * 1024 * 1024,
               max_items: int = 1000) -> Feed:
    _limits(max_bytes, max_items)
    if isinstance(source, bytes):
        if len(source) > max_bytes:
            raise FeedError("feed exceeds byte limit")
        try:
            text = source.decode("utf-8-sig")
        except UnicodeError as exc:
            raise FeedError("feed must be UTF-8") from exc
    elif isinstance(source, str):
        text = source.removeprefix("\ufeff")
        if len(text.encode("utf-8")) > max_bytes:
            raise FeedError("feed exceeds byte limit")
    else:
        raise TypeError("feed source must be str or bytes")
    if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", text, re.IGNORECASE):
        raise FeedError("DTD and entity declarations are not supported")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise FeedError(f"invalid feed XML: {exc}") from exc
    base = urljoin(base_url, root.get(XML_BASE, ""))
    entries: list[Entry] = []
    if root.tag == "rss" and root.get("version") == "2.0":
        channel = root.find("channel")
        if channel is None:
            raise FeedError("RSS requires a channel")
        items = channel.findall("item")
        if len(items) > max_items:
            raise FeedError("feed exceeds item limit")
        for item in items:
            link = _text(item, "link")
            entries.append(Entry(_text(item, "title"), urljoin(base, link) if link else "",
                                 _text(item, "guid"), _text(item, "description"),
                                 _text(item, "author"), _text(item, "pubDate")))
        link = _text(channel, "link")
        return Feed(_text(channel, "title"), urljoin(base, link) if link else "",
                    _text(channel, "description"), tuple(entries), "rss")
    if root.tag == ATOM + "feed":
        items = root.findall(ATOM + "entry")
        if len(items) > max_items:
            raise FeedError("feed exceeds item limit")
        for item in items:
            item_base = urljoin(base, item.get(XML_BASE, ""))
            entries.append(Entry(
                _text(item, ATOM + "title"), _link(item, item_base), _text(item, ATOM + "id"),
                _text(item, ATOM + "summary") or _text(item, ATOM + "content"),
                _text(item, ATOM + "author/" + ATOM + "name")
                or _text(root, ATOM + "author/" + ATOM + "name"),
                _text(item, ATOM + "published") or _text(item, ATOM + "updated"),
            ))
        return Feed(_text(root, ATOM + "title"), _link(root, base),
                    _text(root, ATOM + "subtitle"), tuple(entries), "atom")
    raise FeedError("expected RSS 2.0 or Atom feed")


def fetch_feed(url: str, *, timeout: float = 10, max_bytes: int = 2 * 1024 * 1024,
               max_items: int = 1000) -> Feed:
    _limits(max_bytes, max_items)
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
        raise FeedError("feed URL must be HTTP(S) without embedded credentials")
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise FeedError("timeout must be finite and positive")
    request = Request(url, headers={"User-Agent": "WhisperRSS/0.4", "Accept": "application/atom+xml, application/rss+xml"})
    with urlopen(request, timeout=timeout) as response:
        return parse_feed(response.read(max_bytes + 1), base_url=response.geturl(),
                          max_bytes=max_bytes, max_items=max_items)


EXPORTS = {"parse_feed": parse_feed, "fetch_feed": fetch_feed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    args = parser.parse_args()
    print(json.dumps(asdict(fetch_feed(args.url)), ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
