"""WHISP-416: Python traceback cleaner hiding bridge internals.

When a Whisper program hits a Python-side failure, the raw traceback
is full of bridge plumbing (``py_marshal``, ``pyimport``, lazy
proxies, callback adapters...). This module filters those internal
frames out — by path pattern, configurable — while keeping every
user frame, the chained-exception narrative, and the final exception
line. ``clean_traceback`` renders the filtered text,
``rebuild_clean_traceback`` returns a copy of the exception whose
``__traceback__`` contains only user frames (so even the default
formatter stays clean), and ``install_hook`` swaps ``sys.excepthook``
to the cleaner (restorable via ``uninstall_hook``).
"""
from __future__ import annotations

import linecache
import sys
import traceback as _tb
import types

DEFAULT_INTERNAL_MARKERS = (
    "pyimport.py", "py_marshal", "py_lazy", "py_callback", "py_missing_diag",
    "py_policy", "py_struct_marshal", "py_iter_bridge", "py_with_bridge",
    "py_bytes", "py_datetime", "py_tb_clean", "py_stubs", "py_venv",
    "numpy_bridge", "torch_bridge", "pandas_bridge", "image_bridge",
)


def _norm(path: str) -> str:
    return path.replace("\\", "/").lower()


def is_internal_filename(filename: str, markers=DEFAULT_INTERNAL_MARKERS) -> bool:
    norm = _norm(filename)
    if any(marker in norm for marker in markers):
        return True
    # Generic rule: py_<bridge>.py files living in a runtime package.
    base = norm.rsplit("/", 1)[-1]
    return base.startswith("py_") and "/runtime/" in norm


def _frames_of(tb):
    frames = []
    while tb is not None:
        frames.append(tb)
        tb = tb.tb_next
    return frames


def _kept_frames(exc, markers) -> list:
    frames = _frames_of(exc.__traceback__)
    kept = [f for f in frames
            if not is_internal_filename(f.tb_frame.f_code.co_filename, markers)]
    return kept or frames[-1:]  # never return an empty traceback


def format_clean(exc: BaseException, markers=DEFAULT_INTERNAL_MARKERS) -> str:
    """Render ``exc`` (with chains) without bridge-internal frames."""
    parts: list[str] = []

    def render(e: BaseException, visited: set):
        if id(e) in visited:
            parts.append(f"{type(e).__name__}: <chained exception cycle>\n")
            return
        visited.add(id(e))
        cause = e.__cause__ if e.__cause__ is not None else (
            None if e.__suppress_context__ else e.__context__)
        if cause is not None and cause is not e:
            render(cause, visited)
            link = ("The above exception was the direct cause of the "
                    "following exception:" if e.__cause__ is not None else
                    "During handling of the above exception, another "
                    "exception occurred:")
            parts.append(f"\n{link}\n\n")
        parts.append("Traceback (most recent call last):\n")
        for frame_tb in _kept_frames(e, markers):
            frame = frame_tb.tb_frame
            code = frame.f_code
            parts.append(f'  File "{code.co_filename}", line {frame_tb.tb_lineno}, '
                         f"in {code.co_name}\n")
            source = linecache.getline(code.co_filename, frame_tb.tb_lineno).strip()
            if source:
                parts.append(f"    {source}\n")
        message = str(e)
        parts.append(f"{type(e).__name__}: {message}\n" if message
                     else f"{type(e).__name__}\n")

    render(exc, set())
    return "".join(parts)


def clean_traceback(exc: BaseException, markers=DEFAULT_INTERNAL_MARKERS) -> str:
    return format_clean(exc, markers)


def _rebuild_tb(tb, markers):
    kept = [f for f in _frames_of(tb)
            if not is_internal_filename(f.tb_frame.f_code.co_filename, markers)]
    if not kept:
        kept = _frames_of(tb)[-1:]
    rebuilt = None
    for frame_tb in reversed(kept):
        rebuilt = types.TracebackType(
            rebuilt, frame_tb.tb_frame, frame_tb.tb_frame.f_lasti,
            frame_tb.tb_lineno)
    return rebuilt


def _copy_exc(exc: BaseException, markers, seen: dict):
    if id(exc) in seen:
        return seen[id(exc)]
    clone = exc.__class__.__new__(exc.__class__)
    seen[id(exc)] = clone
    clone.args = exc.args
    clone.__suppress_context__ = exc.__suppress_context__
    clone.__cause__ = _copy_exc(exc.__cause__, markers, seen) \
        if exc.__cause__ is not None else None
    clone.__context__ = _copy_exc(exc.__context__, markers, seen) \
        if exc.__context__ is not None else None
    clone.__traceback__ = _rebuild_tb(exc.__traceback__, markers) \
        if exc.__traceback__ is not None else None
    clone.__dict__.update(getattr(exc, "__dict__", {}))
    return clone


def rebuild_clean_exception(exc: BaseException,
                            markers=DEFAULT_INTERNAL_MARKERS) -> BaseException:
    """Copy of ``exc`` whose traceback chain contains only user frames."""
    return _copy_exc(exc, markers, {})


_previous_hook = None


def _clean_hook(exc_type, exc_value, exc_tb):
    # Rebuild a (shallow) exception view carrying only user frames.
    probe = exc_value
    sys.stderr.write(format_clean(probe))


def install_hook():
    """Install the cleaning excepthook; returns the previous hook."""
    global _previous_hook
    _previous_hook = sys.excepthook
    sys.excepthook = _clean_hook
    return _previous_hook


def uninstall_hook():
    global _previous_hook
    if _previous_hook is not None:
        sys.excepthook = _previous_hook
        _previous_hook = None


__all__ = [
    "DEFAULT_INTERNAL_MARKERS", "is_internal_filename", "format_clean",
    "clean_traceback", "rebuild_clean_exception", "install_hook",
    "uninstall_hook",
]
