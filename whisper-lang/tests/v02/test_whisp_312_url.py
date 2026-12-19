"""WHISP-312 acceptance tests: RFC 3986 URL parsing, building, resolution and query manipulation.

Acceptance: "pytest tests/v02/test_whisp_312_url.py validates URL parsing & query manipulation."
Standards-based references: the RFC 3986 section-3 example URIs and the section-5.4 reference-resolution tables (every
normal and abnormal example); differential checks against Python's ``urllib.parse``.
"""
import random
import sys
import urllib.parse
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.stdlib import url_lib as u
from whisper_lang.stdlib.url_lib import (make_url, query_build, query_parse, url_build, url_join, url_normalize, url_parse, url_query,
                                         url_query_remove, url_query_set, url_with, url_with_query)
from whisper_lang.vm.values import Bool, Float, Int, List, Map, Option, Result, Str, Struct, wmap


def S(x):
    return Str(x)


def ok(r):
    assert isinstance(r, Result) and r.ok, r
    return r.value


def bad(r):
    assert isinstance(r, Result) and not r.ok, r
    d = {k.text: v for k, v in r.value.items}
    return d["code"].text, d["index"].n


def parts(url):
    d = dict(url.fields)

    def o(k):
        v = d[k].value
        return None if v is None else (v.text if isinstance(v, Str) else v.n)
    return (o("scheme"), o("userinfo"), o("host"), o("port"), d["path"].text, o("query"), o("fragment"))


def text(r):
    return ok(r).text


# ================================================================== parsing
RFC3986_S3 = [
    ("foo://example.com:8042/over/there?name=ferret#nose", ("foo", None, "example.com", 8042, "/over/there", "name=ferret", "nose")),
    ("urn:example:animal:ferret:nose", ("urn", None, None, None, "example:animal:ferret:nose", None, None)),
    ("mailto:John.Doe@example.com", ("mailto", None, None, None, "John.Doe@example.com", None, None)),
    ("ftp://ftp.is.co.za/rfc/rfc1808.txt", ("ftp", None, "ftp.is.co.za", None, "/rfc/rfc1808.txt", None, None)),
    ("ldap://[2001:db8::7]/c=GB?objectClass?one", ("ldap", None, "[2001:db8::7]", None, "/c=GB", "objectClass?one", None)),
    ("tel:+1-816-555-1212", ("tel", None, None, None, "+1-816-555-1212", None, None)),
    ("telnet://192.0.2.16:80/", ("telnet", None, "192.0.2.16", 80, "/", None, None)),
    ("news:comp.infosystems.www.servers.unix", ("news", None, None, None, "comp.infosystems.www.servers.unix", None, None)),
    ("https://user:pw@Example.COM:443/a%20b/c?x=1&y=%2F#frag?not/query", ("https", "user:pw", "Example.COM", 443, "/a%20b/c", "x=1&y=%2F", "frag?not/query")),
    ("http://[::1]:8080/", ("http", None, "[::1]", 8080, "/", None, None)),
    ("file:///etc/hosts", ("file", None, "", None, "/etc/hosts", None, None)),
    ("//example.com/p", (None, None, "example.com", None, "/p", None, None)),
    ("/a/b/../c?q#f", (None, None, None, None, "/a/b/../c", "q", "f")),
    ("a/b", (None, None, None, None, "a/b", None, None)), ("?only=query", (None, None, None, None, "", "only=query", None)),
    ("#frag", (None, None, None, None, "", None, "frag")), ("", (None, None, None, None, "", None, None)),
    ("../x", (None, None, None, None, "../x", None, None)), ("http://a?", ("http", None, "a", None, "", "", None)),
    ("http://a#", ("http", None, "a", None, "", None, "")), ("HTTP://A/B", ("HTTP", None, "A", None, "/B", None, None)),
    ("http://u@h@ost/", ("http", "u@h", "ost", None, "/", None, None)) if False else ("http://u%40h@ost/", ("http", "u%40h", "ost", None, "/", None, None)),
]


@pytest.mark.parametrize("src,expected", RFC3986_S3)
def test_parse_components_and_exact_round_trip(src, expected):
    url = ok(url_parse(src))
    assert isinstance(url, Struct) and url.name == "Url"
    assert parts(url) == expected
    assert text(url_build(url)) == src                       # recomposition is exact (RFC 3986 §5.3)


@pytest.mark.parametrize("src,code", [
    ("http://exa mple.com/", "url_bad_char"), ("http://host:99999/", "url_bad_port"), ("http://host:abc/", "url_bad_port"),
    ("http://host:-1/", "url_bad_port"), ("http://[::1/", "url_bad_host"), ("http://[zz::1]/", "url_bad_host"), ("http://[::1]x/", "url_bad_authority"),
    ("http://host/pa th", "url_bad_char"), ("http://host/%zz", "url_bad_escape"), ("http://host/%4", "url_bad_escape"), ("http://host/%", "url_bad_escape"),
    ("1http://x/", "url_bad_scheme"), ("ht tp://x/", "url_bad_scheme"), ("+x://h/", "url_bad_scheme"), ("http://héllo/", "url_non_ascii"),
    ("http://host/ü", "url_non_ascii"), ("http://host/<a>", "url_bad_char"), ('http://host/?q="x"', "url_bad_char"), ("http://host/#a b", "url_bad_char"),
    ("http://host/\\x", "url_bad_char"), ("http://host/{x}", "url_bad_char"), ("http://us er@host/", "url_bad_char"), ("http://h:80:80/", "url_bad_char"),
    ("//h/p\n", "url_bad_char"), ("a b", "url_bad_char"), ("http://host/\t", "url_bad_char"),
])
def test_invalid_urls_are_err_not_exceptions(src, code):
    assert bad(url_parse(src))[0] == code, src


def test_error_index_points_at_the_problem():
    assert bad(url_parse("http://host/pa th")) == ("url_bad_char", 14)
    assert bad(url_parse("http://host/ab%zz")) == ("url_bad_escape", 14)
    assert bad(url_parse("http://héllo/")) [0] == "url_non_ascii"
    assert bad(url_parse(123))[0] == "url_bad_type" and bad(url_parse(None))[0] == "url_bad_type"
    assert ok(url_parse(S("http://a/b"))) == ok(url_parse("http://a/b"))                  # Str accepted like str


def test_empty_port_is_valid_and_dropped_on_recomposition():
    """RFC 3986 3.2.3: port = *DIGIT, and producers should omit an empty port together with its ':'."""
    url = ok(url_parse("http://host:/p"))
    assert parts(url) == ("http", None, "host", None, "/p", None, None)
    assert text(url_build(url)) == "http://host/p"


def test_authority_and_path_structural_rules():
    assert bad(url_build(make_url(scheme="http", host="h", path="p")))[0] == "url_bad_path"      # path after authority needs '/'
    assert bad(url_build(make_url(scheme="x", path="//p")))[0] == "url_bad_path"                 # '//' would read as an authority
    assert bad(url_build(make_url(path="a:b/c")))[0] == "url_bad_path"                           # looks like a scheme
    assert bad(url_build(make_url(userinfo="u", path="/")))[0] == "url_bad_authority"
    assert bad(url_build(make_url(port=80, path="/")))[0] == "url_bad_authority"
    assert bad(url_build(make_url(scheme="http", host="h", port=70000)))[0] == "url_bad_port"
    assert text(url_build(make_url(scheme="http", host="h", port=8080, path="/x", query="a=b", fragment="f"))) == "http://h:8080/x?a=b#f"
    assert bad(url_build(Str("http://x")))[0] == "url_bad_type"
    assert bad(url_build(Struct("Url", (("scheme", Option(None)),))))[0] == "url_bad_type"
    assert bad(url_build(Struct("Url", tuple((k, Str("x") if k == "scheme" else v) for k, v in make_url(path="/").fields))))[0] == "url_bad_type"


# ================================================================== reference resolution (RFC 3986 §5.4)
BASE = "http://a/b/c/d;p?q"
RFC_NORMAL = {"g:h": "g:h", "g": "http://a/b/c/g", "./g": "http://a/b/c/g", "g/": "http://a/b/c/g/", "/g": "http://a/g", "//g": "http://g",
              "?y": "http://a/b/c/d;p?y", "g?y": "http://a/b/c/g?y", "#s": "http://a/b/c/d;p?q#s", "g#s": "http://a/b/c/g#s",
              "g?y#s": "http://a/b/c/g?y#s", ";x": "http://a/b/c/;x", "g;x": "http://a/b/c/g;x", "g;x?y#s": "http://a/b/c/g;x?y#s",
              "": "http://a/b/c/d;p?q", ".": "http://a/b/c/", "./": "http://a/b/c/", "..": "http://a/b/", "../": "http://a/b/",
              "../g": "http://a/b/g", "../..": "http://a/", "../../": "http://a/", "../../g": "http://a/g"}
RFC_ABNORMAL = {"../../../g": "http://a/g", "../../../../g": "http://a/g", "/./g": "http://a/g", "/../g": "http://a/g", "g.": "http://a/b/c/g.",
                ".g": "http://a/b/c/.g", "g..": "http://a/b/c/g..", "..g": "http://a/b/c/..g", "./../g": "http://a/b/g", "./g/.": "http://a/b/c/g/",
                "g/./h": "http://a/b/c/g/h", "g/../h": "http://a/b/c/h", "g;x=1/./y": "http://a/b/c/g;x=1/y", "g;x=1/../y": "http://a/b/c/y",
                "g?y/./x": "http://a/b/c/g?y/./x", "g?y/../x": "http://a/b/c/g?y/../x", "g#s/./x": "http://a/b/c/g#s/./x",
                "g#s/../x": "http://a/b/c/g#s/../x", "http:g": "http:g"}


@pytest.mark.parametrize("ref,expected", list(RFC_NORMAL.items()) + list(RFC_ABNORMAL.items()))
def test_rfc3986_section_5_4_examples(ref, expected):
    assert text(url_build(ok(url_join(BASE, ref)))) == expected


def test_join_accepts_url_structs_and_validates_the_base():
    base = ok(url_parse("http://a/b/c/d;p?q"))
    assert text(url_build(ok(url_join(base, ok(url_parse("../g")))))) == "http://a/b/g"
    assert bad(url_join("/relative/base", "x"))[0] == "url_bad_base"
    assert bad(url_join("http://a/b", "http://exa mple/"))[0] == "url_bad_char"
    assert bad(url_join("http://a/b", 5))[0] == "url_bad_type"
    assert text(url_build(ok(url_join("http://a", "g")))) == "http://a/g"                           # empty base path + host
    assert text(url_build(ok(url_join("http://u:p@h:81/x/y", "z")))) == "http://u:p@h:81/x/z"       # authority inherited


def test_join_agrees_with_urllib_on_random_relative_references():
    rnd = random.Random(3986)
    segs = ["a", "b", "..", ".", "c.d", "e;f", "g%20h", "", "x=y"]
    base = "http://example.org/p/q/r/s?m=1#z"
    for _ in range(500):
        ref = "/".join(rnd.choice(segs) for _ in range(rnd.randint(1, 6)))
        if rnd.random() < .3:
            ref = "/" + ref
        if rnd.random() < .3:
            ref += "?" + rnd.choice(["k=v", "a/b", "x"])      # (empty '?' is preserved by the RFC but dropped by urllib)
        if rnd.random() < .2:
            ref += "#" + rnd.choice(["f", "a/./b"])
        # skip network-path refs, scheme-looking refs and empty path segments ("a//b"): RFC 5.2.4 keeps an empty segment
        # while urllib collapses it, so they are not comparable (the RFC tables above cover the standard behaviour)
        if ref.startswith("//") or ":" in ref.split("/")[0] or "//" in ref.split("?")[0].split("#")[0] or ref == "":
            continue                                    # (an empty ref must NOT inherit the base fragment; urllib does)
        want = urllib.parse.urljoin(base, ref)
        got = text(url_build(ok(url_join(base, ref))))
        assert got == want, (ref, got, want)


# ================================================================== normalization
def test_normalization_examples_and_idempotence():
    cases = {"HTTP://Example.COM:80/a/./b/../c/%7euser?x=%2f#F": "http://example.com/a/c/~user?x=%2F#F",
             "https://EXAMPLE.com:443": "https://example.com/", "http://example.com:8080/": "http://example.com:8080/",
             "http://a/%41%7a%2D%2e%5F": "http://a/Az-._", "http://a/%e2%82%ac": "http://a/%E2%82%AC", "http://A/b/../../c": "http://a/c",
             "ftp://h:21/x": "ftp://h/x", "wss://h:443/s": "wss://h/s", "mailto:A@B.com": "mailto:A@B.com", "HTTP://[::1]:80/": "http://[::1]/",
             "/a/./b/../c": "/a/c", "a/b": "a/b", "http://u%7e@h/": "http://u~@h/"}
    for src, want in cases.items():
        got = text(url_build(ok(url_normalize(src))))
        assert got == want, (src, got)
        assert text(url_build(ok(url_normalize(got)))) == want                                       # idempotent
    assert bad(url_normalize("http://exa mple/"))[0] == "url_bad_char"


# ================================================================== query parameters
def qmap(**kw):
    return wmap([(S(k), S(v)) for k, v in kw.items()])


def test_query_parse_basics_flags_empties_plus_and_escapes():
    assert ok(query_parse("a=1&b=two+words&c=%C3%A9&d=")) == wmap([(S("a"), S("1")), (S("b"), S("two words")), (S("c"), S("é")), (S("d"), S(""))])
    assert ok(query_parse("?x=1")) == qmap(x="1") and ok(query_parse("")) == Map(()) and ok(query_parse("&&a=1&&")) == qmap(a="1")
    assert ok(query_parse("flag&k=v")) == qmap(flag="", k="v")
    assert ok(query_parse("a=b=c")) == qmap(a="b=c")
    assert ok(query_parse("a=b+c", form=False)) == qmap(a="b+c")
    assert ok(query_parse("a%20b=c%26d")) == qmap(**{"a b": "c&d"})
    assert ok(query_parse(S("k=v"))) == qmap(k="v")


def test_query_duplicates_policies():
    assert ok(query_parse("a=1&a=2&a=3")) == qmap(a="3")
    assert ok(query_parse("a=1&a=2", duplicates="first")) == qmap(a="1")
    assert ok(query_parse("a=1&b=0&a=2", duplicates="list")) == wmap([(S("a"), List((S("1"), S("2")))), (S("b"), List((S("0"),)))])
    assert bad(query_parse("a=1&a=2", duplicates="error")) == ("url_duplicate_param", 4)
    assert bad(query_parse("a=1", duplicates="newest"))[0] == "url_bad_option"


def test_query_errors_have_positions_and_types_are_checked():
    assert bad(query_parse("a=1&b=%zz")) == ("url_bad_escape", 6)
    assert bad(query_parse("a=%C3%28"))[0] == "url_bad_query"
    assert bad(query_parse("%G=1"))[0] == "url_bad_escape"
    assert bad(query_parse(123))[0] == "url_bad_type"


def test_query_build_orders_encodes_and_formats_values():
    assert text(query_build(wmap([(S("b"), S("2")), (S("a"), S("x y&z"))]))) == "a=x+y%26z&b=2"
    assert text(query_build(wmap([(S("a"), S("x y"))]), form=False)) == "a=x%20y"
    pairs = List((List((S("z"), S("1"))), List((S("a"), S("2"))), List((S("z"), S("3")))))
    assert text(query_build(pairs)) == "z=1&a=2&z=3"                                                 # list-of-pairs keeps order & repeats
    assert text(query_build(wmap([(S("t"), List((S("x"), Int(2), Bool(True)))), (S("f"), Float(1.5)), (S("n"), Option(None)),
                                  (S("o"), Option(Int(7)))]))) == "f=1.5&o=7&t=x&t=2&t=true"
    assert text(query_build(Map(()))) == "" and text(query_build(List(()))) == ""
    assert text(query_build(wmap([(S("é €"), S("😀"))]))) == "%C3%A9+%E2%82%AC=%F0%9F%98%80"
    for badv in (S("x"), Int(1), List((S("x"),)), List((List((S("a"),)),)), wmap([(Int(1), S("v"))]), wmap([(S("k"), Map(()))])):
        assert not query_build(badv).ok


def test_query_round_trip_and_agreement_with_urllib_on_random_params():
    rnd = random.Random(88)
    alphabet = "abc XYZ019&=+%?#/é€😀;,\n"
    for _ in range(400):
        params = {"".join(rnd.choice(alphabet) for _ in range(rnd.randint(1, 5))): "".join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 6)))
                  for _ in range(rnd.randint(0, 5))}
        m = wmap([(S(k), S(v)) for k, v in params.items()])
        built = text(query_build(m))
        assert ok(query_parse(built)) == m
        # key order is the Whisper Map's own (it sorts by each key's formatted form, not by raw string order)
        want = urllib.parse.urlencode([(k.text, v.text) for k, v in m.items], quote_via=urllib.parse.quote_plus)
        assert built == want, (params, built, want)
        assert dict(urllib.parse.parse_qsl(built, keep_blank_values=True)) == params


# ================================================================== URL modification
def test_url_with_replaces_and_removes_components():
    url = ok(url_parse("http://h/p?a=1#f"))
    assert text(url_build(ok(url_with(url, scheme="https", port=8443)))) == "https://h:8443/p?a=1#f"
    assert text(url_build(ok(url_with(url, fragment=None, query=None, path="/new")))) == "http://h/new"
    assert text(url_build(ok(url_with(url, host="[::1]", userinfo="me")))) == "http://me@[::1]/p?a=1#f"
    assert bad(url_with(url, host="bad host"))[0] == "url_bad_char" and bad(url_with(url, port=70000))[0] == "url_bad_port"
    assert bad(url_with(url, nonsense=1))[0] == "url_bad_option" and bad(url_with(Str("x")))[0] == "url_bad_type"


def test_query_edit_helpers_keep_other_params_and_order():
    url = ok(url_parse("http://h/p?b=2&a=1&c=3#frag"))
    assert ok(url_query(url)) == wmap([(S("a"), S("1")), (S("b"), S("2")), (S("c"), S("3"))])
    assert text(url_build(ok(url_query_set(url, "a", S("one two"))))) == "http://h/p?b=2&a=one+two&c=3#frag"
    assert text(url_build(ok(url_query_set(url, "z", Int(9))))) == "http://h/p?b=2&a=1&c=3&z=9#frag"
    assert text(url_build(ok(url_query_remove(url, "b")))) == "http://h/p?a=1&c=3#frag"
    assert text(url_build(ok(url_query_remove(ok(url_query_remove(url, "a")), "b")))) == "http://h/p?c=3#frag"
    only = ok(url_parse("http://h/p?k=v"))
    assert text(url_build(ok(url_query_remove(only, "k")))) == "http://h/p"                          # no dangling '?'
    assert text(url_build(ok(url_query_remove(only, "nope")))) == "http://h/p?k=v"
    assert text(url_build(ok(url_query_set(ok(url_parse("http://h/p")), "q", S("1"))))) == "http://h/p?q=1"
    assert ok(url_query(ok(url_parse("http://h/p")))) == Map(())


def test_url_with_query_replaces_the_whole_query():
    url = ok(url_parse("http://h/p?old=1#f"))
    new = ok(url_with_query(url, wmap([(S("x"), S("a b")), (S("y"), Int(2))])))
    assert text(url_build(new)) == "http://h/p?x=a+b&y=2#f"
    assert text(url_build(ok(url_with_query(url, Map(()))))) == "http://h/p#f"
    assert not url_with_query(url, S("nope")).ok


def test_end_to_end_build_a_request_url_from_scratch():
    base = ok(url_parse("https://api.example.com/v1/"))
    full = ok(url_join(base, "items"))
    full = ok(url_with_query(full, wmap([(S("q"), S("blue shoes")), (S("page"), Int(2)), (S("tags"), List((S("a"), S("b"))))])))
    assert text(url_build(full)) == "https://api.example.com/v1/items?page=2&q=blue+shoes&tags=a&tags=b"
    assert ok(url_query(full, duplicates="list")).items[2][1] == List((S("a"), S("b")))
    assert text(url_build(ok(url_normalize(full)))) == text(url_build(full))


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-p", "no:cacheprovider"])
    if rc == 0:
        print("WHISP-312 PASS: RFC 3986 URL parse/build/join/normalize and query manipulation verified")
    raise SystemExit(rc)
