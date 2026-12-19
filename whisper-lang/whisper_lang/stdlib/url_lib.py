"""Whisper stdlib: ``std.url`` RFC 3986 URL parser, builder & query params (WHISP-312).

``url_parse(text)`` splits a URI or relative reference into a ``Struct("Url", ...)`` with fields ``scheme``, ``userinfo``,
``host``, ``port`` (all ``Option``), ``path`` (``Str``), ``query``, ``fragment`` (``Option``); ``url_build`` recomposes it
(RFC 3986 §5.3); ``url_join`` resolves a reference against a base (§5.2, strict); ``url_normalize`` applies the §6.2
syntax-based normalizations; ``query_parse`` / ``query_build`` and the ``url_query*`` helpers work with query parameters
as Whisper ``Map`` values.

Strict by design: every component is validated against its RFC 3986 grammar (percent-escapes must be ``%HH``, characters
outside the allowed sets - including raw spaces and any non-ASCII text - are errors; percent-encode them first with
``std.base64``'s ``url_encode``).  Every function returns ``Result``: ``Result(True, value)`` or
``Result(False, Map{code, message, index})`` with the 0-based offset of the problem (``-1`` when none).
"""
from __future__ import annotations

import ipaddress
import re
from typing import Any, Optional

from whisper_lang.stdlib import encoding_lib as enc
from whisper_lang.vm.values import Bool, Float, Int, List, Map, Option, Result, Str, Struct, wmap

__all__ = ["url_parse", "url_build", "url_join", "url_normalize", "url_with", "query_parse", "query_build", "url_query",
           "url_with_query", "url_query_set", "url_query_remove", "make_url", "ok", "err", "DEFAULT_PORTS"]

DEFAULT_PORTS = {"http": 80, "https": 443, "ftp": 21, "ws": 80, "wss": 443, "ssh": 22}
_ALPHA_DIGIT = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
_UNRESERVED = set(_ALPHA_DIGIT + "-._~")
_SUBDELIMS = set("!$&'()*+,;=")
_PCHAR = _UNRESERVED | _SUBDELIMS | set(":@")
_USERINFO = _UNRESERVED | _SUBDELIMS | {":"}
_REGNAME = _UNRESERVED | _SUBDELIMS
_QF = _PCHAR | set("/?")
_PATH = _PCHAR | {"/"}
_HEX = set("0123456789abcdefABCDEF")
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*$")
_APPENDIX_B = re.compile(r"^(?:([^:/?#]+):)?(?://([^/?#]*))?([^?#]*)(?:\?([^#]*))?(?:#(.*))?$", re.S)
_IPV_FUTURE = re.compile(r"^v[0-9A-Fa-f]+\.[A-Za-z0-9\-._~!$&'()*+,;=:]+$")


def ok(value: Any) -> Result:
    return Result(True, value)


def err(code: str, message: str, index: int = -1) -> Result:
    return Result(False, wmap([(Str("code"), Str(code)), (Str("message"), Str(message)), (Str("index"), Int(index))]))


class _Fail(Exception):
    def __init__(self, code: str, message: str, index: int = -1) -> None:
        super().__init__(message)
        self.code, self.message, self.index = code, message, index

    def result(self) -> Result:
        return err(self.code, self.message, self.index)


def _check_chars(s: str, allowed: set, what: str, base: int = 0) -> None:
    i = 0
    while i < len(s):
        c = s[i]
        if c == "%":
            if s[i + 1:i + 3] == "" or len(s[i + 1:i + 3]) < 2 or not (s[i + 1] in _HEX and s[i + 2] in _HEX):
                raise _Fail("url_bad_escape", f"'%' in the {what} must be followed by two hex digits", base + i)
            i += 3
            continue
        if ord(c) > 127:
            raise _Fail("url_non_ascii", f"non-ASCII character {c!r} in the {what}: percent-encode it first", base + i)
        if c not in allowed:
            raise _Fail("url_bad_char", f"character {c!r} is not allowed in the {what}", base + i)
        i += 1


# ====================================================================== Url value
def _opt(v: Optional[Any]) -> Option:
    return Option(None if v is None else v)


def make_url(scheme: Optional[str] = None, userinfo: Optional[str] = None, host: Optional[str] = None, port: Optional[int] = None,
             path: str = "", query: Optional[str] = None, fragment: Optional[str] = None) -> Struct:
    """Construct a ``Url`` struct from plain Python values (no validation: use ``url_build`` to validate)."""
    return Struct("Url", (("scheme", _opt(None if scheme is None else Str(scheme))), ("userinfo", _opt(None if userinfo is None else Str(userinfo))),
                          ("host", _opt(None if host is None else Str(host))), ("port", _opt(None if port is None else Int(port))),
                          ("path", Str(path)), ("query", _opt(None if query is None else Str(query))),
                          ("fragment", _opt(None if fragment is None else Str(fragment)))))


def _fields(url: Any) -> dict:
    if not isinstance(url, Struct) or url.name != "Url":
        raise _Fail("url_bad_type", f"expected a Url struct, got {type(url).__name__}")
    d = dict(url.fields)
    if set(d) != {"scheme", "userinfo", "host", "port", "path", "query", "fragment"}:
        raise _Fail("url_bad_type", "malformed Url struct (wrong fields)")

    def o(name: str, kind: type) -> Optional[Any]:
        v = d[name]
        if not isinstance(v, Option) or (v.value is not None and not isinstance(v.value, kind)):
            raise _Fail("url_bad_type", f"Url.{name} must be Option<{kind.__name__}>")
        return None if v.value is None else (v.value.text if kind is Str else v.value.n)
    if not isinstance(d["path"], Str):
        raise _Fail("url_bad_type", "Url.path must be Str")
    return {"scheme": o("scheme", Str), "userinfo": o("userinfo", Str), "host": o("host", Str), "port": o("port", Int),
            "path": d["path"].text, "query": o("query", Str), "fragment": o("fragment", Str)}


def _validate(c: dict, bases: Optional[dict] = None) -> None:
    """Check every component against its RFC 3986 grammar. ``bases`` maps component -> offset in the original text so
    error indexes point into the string the caller wrote (omitted for structs: offsets are then component-relative)."""
    b = bases or {}
    if c["scheme"] is not None and not _SCHEME.match(c["scheme"]):
        raise _Fail("url_bad_scheme", f"invalid scheme {c['scheme']!r}", 0)
    if c["host"] is None and (c["userinfo"] is not None or c["port"] is not None):
        raise _Fail("url_bad_authority", "userinfo or port without a host")
    if c["userinfo"] is not None:
        _check_chars(c["userinfo"], _USERINFO, "userinfo", b.get("userinfo", 0))
    if c["host"] is not None:
        _check_host(c["host"], b.get("host", 0))
    if c["port"] is not None and (isinstance(c["port"], bool) or not 0 <= c["port"] <= 65535):
        raise _Fail("url_bad_port", f"port {c['port']} is out of range 0..65535")
    _check_chars(c["path"], _PATH, "path", b.get("path", 0))
    if c["host"] is not None and c["path"] and not c["path"].startswith("/"):
        raise _Fail("url_bad_path", "a path after an authority must be empty or start with '/'")
    if c["host"] is None and c["path"].startswith("//"):
        raise _Fail("url_bad_path", "a path without an authority must not start with '//'")
    if c["scheme"] is None and c["host"] is None and ":" in c["path"].split("/", 1)[0]:
        raise _Fail("url_bad_path", "the first segment of a relative reference must not contain ':'")
    if c["query"] is not None:
        _check_chars(c["query"], _QF, "query", b.get("query", 0))
    if c["fragment"] is not None:
        _check_chars(c["fragment"], _QF, "fragment", b.get("fragment", 0))


def _check_host(host: str, base: int = 0) -> None:
    if host.startswith("["):
        if not host.endswith("]"):
            raise _Fail("url_bad_host", "unterminated IP literal", base + len(host))
        inner = host[1:-1]
        if _IPV_FUTURE.match(inner):
            return
        try:
            ipaddress.IPv6Address(inner)
        except ValueError:
            raise _Fail("url_bad_host", f"{inner!r} is not an IPv6 address", base + 1)
        return
    _check_chars(host, _REGNAME, "host", base)


# ====================================================================== parse / build
def url_parse(text: Any) -> Result:
    """Parse a URI or relative reference into a ``Url`` struct."""
    if isinstance(text, Str):
        text = text.text
    if not isinstance(text, str):
        return err("url_bad_type", f"url must be Str, got {type(text).__name__}")
    try:
        m = _APPENDIX_B.match(text)
        scheme, auth, path, query, frag = m.groups()
        userinfo = host = port = None
        if auth is not None:
            rest = auth
            if "@" in rest:
                userinfo, rest = rest.rsplit("@", 1)
            if rest.startswith("["):
                end = rest.find("]")
                if end < 0:
                    raise _Fail("url_bad_host", "unterminated IP literal", text.find("[") )
                host, tail = rest[:end + 1], rest[end + 1:]
                if tail:
                    if not tail.startswith(":"):
                        raise _Fail("url_bad_authority", "unexpected text after the IP literal", text.find("]") + 1)
                    port_s = tail[1:]
                else:
                    port_s = None
            elif ":" in rest:
                host, port_s = rest.rsplit(":", 1)
            else:
                host, port_s = rest, None
            if port_s is not None and port_s != "":
                if not port_s.isascii() or not port_s.isdigit():
                    raise _Fail("url_bad_port", f"port {port_s!r} is not a number", text.find(port_s))
                port = int(port_s)
        c = {"scheme": scheme, "userinfo": userinfo, "host": host, "port": port, "path": path, "query": query, "fragment": frag}
        if scheme is not None and not _SCHEME.match(scheme):
            raise _Fail("url_bad_scheme", f"invalid scheme {scheme!r}", 0)
        bases = {"path": m.start(3), "query": m.start(4) if query is not None else 0, "fragment": m.start(5) if frag is not None else 0}
        if auth is not None:
            a0 = m.start(2)
            bases["userinfo"] = a0
            bases["host"] = a0 + (len(userinfo) + 1 if userinfo is not None else 0)
        _validate(c, bases)
        return ok(make_url(**c))
    except _Fail as exc:
        return exc.result()


def _recompose(c: dict) -> str:
    out = ""
    if c["scheme"] is not None:
        out += c["scheme"] + ":"
    if c["host"] is not None:
        out += "//"
        if c["userinfo"] is not None:
            out += c["userinfo"] + "@"
        out += c["host"]
        if c["port"] is not None:
            out += f":{c['port']}"
    out += c["path"]
    if c["query"] is not None:
        out += "?" + c["query"]
    if c["fragment"] is not None:
        out += "#" + c["fragment"]
    return out


def url_build(url: Any) -> Result:
    """Validate a ``Url`` struct and recompose it as text (RFC 3986 §5.3)."""
    try:
        c = _fields(url)
        _validate(c)
        return ok(Str(_recompose(c)))
    except _Fail as exc:
        return exc.result()


def url_with(url: Any, **changes: Any) -> Result:
    """Copy of ``url`` with some components replaced (plain Python values; ``None`` removes an optional component)."""
    try:
        c = _fields(url)
        unknown = set(changes) - set(c)
        if unknown:
            raise _Fail("url_bad_option", f"unknown component(s): {sorted(unknown)}")
        c.update(changes)
        _validate(c)
        return ok(make_url(**c))
    except _Fail as exc:
        return exc.result()


# ====================================================================== reference resolution (§5.2) & normalization (§6.2)
def _remove_dot_segments(path: str) -> str:
    out: list = []
    inp = path
    while inp:
        if inp.startswith("../"):
            inp = inp[3:]
        elif inp.startswith("./"):
            inp = inp[2:]
        elif inp.startswith("/./"):
            inp = inp[2:]
        elif inp == "/.":
            inp = "/"
        elif inp.startswith("/../"):
            inp = inp[3:]
            if out:
                out.pop()
        elif inp == "/..":
            inp = "/"
            if out:
                out.pop()
        elif inp in (".", ".."):
            inp = ""
        else:
            start = 1 if inp.startswith("/") else 0
            nxt = inp.find("/", start)
            seg, inp = (inp, "") if nxt < 0 else (inp[:nxt], inp[nxt:])
            out.append(seg)
    return "".join(out)


def url_join(base: Any, reference: Any) -> Result:
    """Resolve ``reference`` against ``base`` (strict RFC 3986 §5.2.2). ``base`` must be absolute (have a scheme)."""
    try:
        b = _as_components(base)
        r = _as_components(reference)
        if b["scheme"] is None:
            raise _Fail("url_bad_base", "the base URL must have a scheme")
        t = {"fragment": r["fragment"]}
        if r["scheme"] is not None:
            t.update(scheme=r["scheme"], userinfo=r["userinfo"], host=r["host"], port=r["port"],
                     path=_remove_dot_segments(r["path"]), query=r["query"])
        else:
            if r["host"] is not None:
                t.update(userinfo=r["userinfo"], host=r["host"], port=r["port"], path=_remove_dot_segments(r["path"]), query=r["query"])
            else:
                if r["path"] == "":
                    t["path"] = b["path"]
                    t["query"] = r["query"] if r["query"] is not None else b["query"]
                else:
                    if r["path"].startswith("/"):
                        t["path"] = _remove_dot_segments(r["path"])
                    else:
                        if b["host"] is not None and b["path"] == "":
                            merged = "/" + r["path"]
                        else:
                            merged = b["path"][:b["path"].rfind("/") + 1] + r["path"]
                        t["path"] = _remove_dot_segments(merged)
                    t["query"] = r["query"]
                t.update(userinfo=b["userinfo"], host=b["host"], port=b["port"])
            t["scheme"] = b["scheme"]
        _validate(t)
        return ok(make_url(**t))
    except _Fail as exc:
        return exc.result()


def _as_components(v: Any) -> dict:
    if isinstance(v, (Str, str)):
        r = url_parse(v)
        if not r.ok:
            d = {k.text: x for k, x in r.value.items}
            raise _Fail(d["code"].text, d["message"].text, d["index"].n)
        v = r.value
    return _fields(v)


def _norm_escapes(s: str) -> str:
    def fix(m: "re.Match[str]") -> str:
        ch = chr(int(m.group(1), 16))
        return ch if ch in _UNRESERVED else "%" + m.group(1).upper()
    return re.sub(r"%([0-9A-Fa-f]{2})", fix, s)


def url_normalize(url: Any) -> Result:
    """Syntax-based normalization: lowercase scheme/host, drop default ports, uppercase %-hex, decode unreserved escapes,
    remove dot segments, and use ``/`` for an empty path under an authority."""
    try:
        c = _as_components(url)
        _validate(c)
        n = dict(c)
        if n["scheme"] is not None:
            n["scheme"] = n["scheme"].lower()
        if n["host"] is not None:
            n["host"] = _norm_escapes(n["host"]).lower()
        if n["userinfo"] is not None:
            n["userinfo"] = _norm_escapes(n["userinfo"])
        if n["port"] is not None and DEFAULT_PORTS.get(n["scheme"] or "") == n["port"]:
            n["port"] = None
        n["path"] = _remove_dot_segments(_norm_escapes(n["path"])) if (n["scheme"] is not None or n["path"].startswith("/")) else _norm_escapes(n["path"])
        if n["host"] is not None and n["path"] == "":
            n["path"] = "/"
        for k in ("query", "fragment"):
            if n[k] is not None:
                n[k] = _norm_escapes(n[k])
        _validate(n)
        return ok(make_url(**n))
    except _Fail as exc:
        return exc.result()


# ====================================================================== query parameters
def _scalar_text(v: Any, key: str) -> Optional[str]:
    if isinstance(v, Str):
        return v.text
    if isinstance(v, Bool):
        return "true" if v.n else "false"
    if isinstance(v, (Int, Float)):
        return str(v.n)
    if isinstance(v, Option):
        return None if v.value is None else _scalar_text(v.value, key)
    raise _Fail("url_bad_value", f"query value for {key!r} must be Str/Int/Float/Bool/Option or a List of those, got {type(v).__name__}")


def query_parse(text: Any, *, duplicates: str = "last", form: bool = True) -> Result:
    """Parse ``a=1&b=2`` into a ``Map`` of ``Str`` -> ``Str`` (``duplicates="list"``: ``Str`` -> ``List`` of ``Str``).

    A key without ``=`` has the value ``""``; empty segments are skipped; ``form=True`` reads ``+`` as a space."""
    if isinstance(text, Str):
        text = text.text
    if not isinstance(text, str):
        return err("url_bad_type", f"query must be Str, got {type(text).__name__}")
    if duplicates not in ("last", "first", "list", "error"):
        return err("url_bad_option", "duplicates must be 'last', 'first', 'list' or 'error'")
    if text.startswith("?"):
        text = text[1:]
    pairs: dict = {}
    offset = 0
    for seg in text.split("&"):
        start, offset = offset, offset + len(seg) + 1
        if seg == "":
            continue
        k, _, v = seg.partition("=")
        kr, vr = enc.url_decode(k, plus_as_space=form), enc.url_decode(v, plus_as_space=form)
        for r, part_start in ((kr, start), (vr, start + len(k) + 1)):      # offsets of the key / value inside the whole query
            if not r.ok:
                d = {kk.text: x for kk, x in r.value.items}
                return err("url_bad_escape" if d["code"].text == "enc_bad_escape" else "url_bad_query", d["message"].text,
                           part_start + max(d["index"].n, 0))
        key, val = kr.value.text, vr.value.text
        if key in pairs:
            if duplicates == "error":
                return err("url_duplicate_param", f"query parameter {key!r} appears more than once", start)
            if duplicates == "first":
                continue
            if duplicates == "list":
                pairs[key].append(val)
                continue
            pairs[key] = [val]
        else:
            pairs[key] = [val]
    if duplicates == "list":
        return ok(wmap([(Str(k), List(tuple(Str(x) for x in v))) for k, v in pairs.items()]))
    return ok(wmap([(Str(k), Str(v[-1] if duplicates == "last" else v[0])) for k, v in pairs.items()]))


def query_build(params: Any, *, form: bool = True) -> Result:
    """Build a query string from a ``Map`` (keys in sorted order) or a ``List`` of ``[key, value]`` pairs (order kept).

    List values repeat the key; ``Option(None)`` values are omitted; ``form=True`` writes spaces as ``+``."""
    try:
        items: list = []
        if isinstance(params, Map):
            items = [(k, v) for k, v in params.items]
        elif isinstance(params, List):
            for i, p in enumerate(params.items):
                if not isinstance(p, List) or len(p.items) != 2:
                    raise _Fail("url_bad_value", f"pair {i} must be a List of [key, value]", i)
                items.append((p.items[0], p.items[1]))
        else:
            raise _Fail("url_bad_type", f"params must be a Map or a List of pairs, got {type(params).__name__}")
        parts: list = []
        for k, v in items:
            if not isinstance(k, Str):
                raise _Fail("url_bad_value", "query keys must be Str")
            vals = list(v.items) if isinstance(v, List) else [v]
            for x in vals:
                t = _scalar_text(x, k.text)
                if t is None:
                    continue
                ek = enc.url_encode(k.text, plus_for_space=form).value.text
                ev = enc.url_encode(t, plus_for_space=form).value.text
                parts.append(f"{ek}={ev}")
        return ok(Str("&".join(parts)))
    except _Fail as exc:
        return exc.result()


def url_query(url: Any, **kw) -> Result:
    """The query of ``url`` as a ``Map`` (empty ``Map`` when there is none)."""
    try:
        q = _fields(url)["query"]
    except _Fail as exc:
        return exc.result()
    return query_parse(q or "", **kw)


def url_with_query(url: Any, params: Any, *, form: bool = True) -> Result:
    """``url`` with its query replaced by ``params`` (an empty ``Map`` removes the query)."""
    r = query_build(params, form=form)
    if not r.ok:
        return r
    return url_with(url, query=r.value.text or None)


def url_query_set(url: Any, key: str, value: Any, *, form: bool = True) -> Result:
    """Set (or replace) one query parameter, keeping the others (and their order) untouched."""
    return _edit_query(url, key, value, form)


def url_query_remove(url: Any, key: str, *, form: bool = True) -> Result:
    return _edit_query(url, key, None, form)


def _edit_query(url: Any, key: str, value: Any, form: bool) -> Result:
    try:
        c = _fields(url)
    except _Fail as exc:
        return exc.result()
    r = query_parse(c["query"] or "", duplicates="list", form=form)
    if not r.ok:
        return r
    pairs: list = []
    placed = False
    # keep order of first appearance, one pair per original occurrence
    for seg in (c["query"] or "").split("&"):
        if seg == "":
            continue
        k = enc.url_decode(seg.partition("=")[0], plus_as_space=form).value.text
        v = enc.url_decode(seg.partition("=")[2], plus_as_space=form).value.text
        if k == key:
            if value is not None and not placed:
                pairs.append((k, value)); placed = True
            continue
        pairs.append((k, Str(v)))
    if value is not None and not placed:
        pairs.append((key, value))
    built = query_build(List(tuple(List((Str(k), v if not isinstance(v, str) else Str(v))) for k, v in pairs)), form=form)
    if not built.ok:
        return built
    return url_with(url, query=built.value.text or None)


def main() -> None:
    r = url_parse("https://user@example.com:8443/a/b?x=1#top")
    assert r.ok and url_build(r.value).value == Str("https://user@example.com:8443/a/b?x=1#top")
    assert url_join("http://a/b/c/d;p?q", "../g").value == url_parse("http://a/b/g").value
    assert query_parse("a=1&b=two+words").value == wmap([(Str("a"), Str("1")), (Str("b"), Str("two words"))])
    print("WHISP-312_OK")
    print("PASS")


if __name__ == "__main__":
    main()
