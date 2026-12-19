"""WHISP-302: std.path — cross-platform path manipulation.

Pure lexical path operations for Whisper programs. Every function takes
an optional ``style`` (``"posix"``, ``"windows"`` or ``"auto"``); results
are identical on any host OS, so a Whisper program behaves the same in
CI, on a developer's Windows box, and on a Linux server. ``auto`` infers
Windows style from a drive letter or backslash separators, POSIX
otherwise. ``.``/``..`` segments are resolved lexically (no filesystem
access), trailing separators are trimmed (except roots), and invalid
inputs raise ``PathError`` (a ValueError).
"""
from __future__ import annotations

import re

_WIN_DRIVE = re.compile(r"^[A-Za-z]:")
_STYLES = ("posix", "windows", "auto")


class PathError(ValueError):
    pass


def _style_of(path: str, style: str) -> str:
    if style not in _STYLES:
        raise PathError(f"unknown path style {style!r}; expected one of {_STYLES}")
    if style != "auto":
        return style
    if _WIN_DRIVE.match(path) or "\\" in path:
        return "windows"
    return "posix"


def _sep(style: str) -> str:
    return "\\" if style == "windows" else "/"


def _split(path: str, style: str) -> tuple[str, list[str]]:
    """Return (root prefix, segments) with separators normalized lexically."""
    if not isinstance(path, str) or not path:
        raise PathError(f"path must be a non-empty string, got {path!r}")
    p = path.replace("\\", "/") if style == "windows" else path
    root = ""
    if style == "windows" and _WIN_DRIVE.match(p):
        root, p = p[:2], p[2:]
    if p.startswith("/"):
        root += "/"
        p = p.lstrip("/")
    segments = [seg for seg in p.split("/") if seg not in ("", ".")]
    return root, segments


def _norm_segments(segments: list[str]) -> list[str]:
    out: list[str] = []
    for seg in segments:
        if seg == "..":
            if out and out[-1] != "..":
                out.pop()
            else:
                out.append(seg)
        else:
            out.append(seg)
    return out


def _render(root: str, segments: list[str], style: str) -> str:
    sep = _sep(style)
    root_disp = root.replace("/", sep) if style == "windows" else root
    if not segments:
        return root_disp or "."
    return root_disp + sep.join(segments)


def normalize(path: str, style: str = "auto") -> str:
    st = _style_of(path, style)
    root, segs = _split(path, st)
    return _render(root, _norm_segments(segs), st)


def join(*parts: str, style: str = "auto") -> str:
    """Join parts; an absolute part discards everything before it."""
    if not parts:
        raise PathError("join() needs at least one path part")
    st = _style_of(parts[0], style)
    root, segs = "", []
    for part in parts:
        if not isinstance(part, str) or not part:
            raise PathError(f"join part must be a non-empty string, got {part!r}")
        p_root, p_segs = _split(part, st)
        if p_root:
            root, segs = p_root, []
        segs.extend(p_segs)
    return _render(root, _norm_segments(segs), st)


def name(path: str, style: str = "auto") -> str:
    st = _style_of(path, style)
    _root, segs = _split(path, st)
    return segs[-1] if segs else ""


def stem(path: str, style: str = "auto") -> str:
    """Final component without its extension (``a/b.wh`` -> ``b``)."""
    n = name(path, style)
    if "." in n[1:]:
        return n.rsplit(".", 1)[0]
    return n


def ext(path: str, style: str = "auto") -> str:
    """Extension including the dot (``a/b.wh`` -> ``.wh``), or ``""``."""
    n = name(path, style)
    if "." in n[1:]:
        return "." + n.rsplit(".", 1)[1]
    return ""


def parent(path: str, style: str = "auto") -> str:
    st = _style_of(path, style)
    p_root, segs = _split(path, st)
    return _render(p_root, _norm_segments(segs[:-1]), st)


def with_ext(path: str, new_ext: str, style: str = "auto") -> str:
    """Replace the extension (``new_ext`` may omit the dot; ``""`` removes it)."""
    if not isinstance(new_ext, str):
        raise PathError(f"extension must be a string, got {new_ext!r}")
    if new_ext and not new_ext.startswith("."):
        new_ext = "." + new_ext
    st = _style_of(path, style)
    n = name(path, style)
    if n == "":
        raise PathError(f"cannot set extension on root path {path!r}")
    base = n.rsplit(".", 1)[0] if "." in n[1:] else n
    if not parent(path, st) or parent(path, st) == ".":
        return base + new_ext
    return join(parent(path, st), base + new_ext, style=st)


def is_absolute(path: str, style: str = "auto") -> bool:
    st = _style_of(path, style)
    root, _segs = _split(path, st)
    return root.startswith("/") or bool(_WIN_DRIVE.match(root))


def resolve(path: str, cwd: str | None = None, style: str = "auto") -> str:
    """Lexically resolve to an absolute path (against ``cwd`` if relative)."""
    st = _style_of(path, style)
    if is_absolute(path, st):
        return normalize(path, st)
    base = cwd if cwd is not None else (("C:\\" if st == "windows" else "/"))
    return normalize(join(base, path, style=st), st)


def relative_to(path: str, base: str, style: str = "auto") -> str:
    """Path of ``path`` relative to ``base``; PathError if unrelated roots."""
    st = _style_of(path, style)
    p_root, p_segs = _split(normalize(path, st), st)
    b_root, b_segs = _split(normalize(base, st), st)
    if p_root.lower() != b_root.lower() and st == "windows":
        raise PathError(f"{path!r} is not relative to {base!r} (different roots)")
    if p_root != b_root and st == "posix":
        raise PathError(f"{path!r} is not relative to {base!r} (different roots)")
    p_segs, b_segs = _norm_segments(p_segs), _norm_segments(b_segs)
    i = 0
    while i < len(p_segs) and i < len(b_segs) and p_segs[i] == b_segs[i]:
        i += 1
    rel = [".."] * (len(b_segs) - i) + p_segs[i:]
    return _render("", rel, st) if rel else "."
