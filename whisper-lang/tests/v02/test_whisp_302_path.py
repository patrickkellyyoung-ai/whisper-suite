"""WHISP-302 acceptance: Windows & POSIX path operations (host-independent)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.path_lib import (  # noqa: E402
    PathError, ext, is_absolute, join, name, normalize, parent,
    relative_to, resolve, stem, with_ext,
)


def test_posix_operations():
    assert join("a", "b", "c.txt", style="posix") == "a/b/c.txt"
    assert join("/usr", "local", style="posix") == "/usr/local"
    assert join("a", "/abs", style="posix") == "/abs"  # absolute discards prior
    assert stem("src/main.wh", style="posix") == "main"
    assert ext("src/main.wh", style="posix") == ".wh"
    assert stem("archive.tar.gz", style="posix") == "archive.tar"
    assert ext("archive.tar.gz", style="posix") == ".gz"
    assert ext("noext", style="posix") == "" and stem("noext", style="posix") == "noext"
    assert ext(".hidden", style="posix") == "" and stem(".hidden", style="posix") == ".hidden"
    assert parent("a/b/c.txt", style="posix") == "a/b"
    assert parent("/a", style="posix") == "/"
    assert name("a/b/", style="posix") == "b"
    assert with_ext("a/b.wh", "txt", style="posix") == "a/b.txt"
    assert with_ext("a/b.wh", ".md", style="posix") == "a/b.md"
    assert with_ext("a/b.wh", "", style="posix") == "a/b"
    assert with_ext("file", ".wh", style="posix") == "file.wh"


def test_windows_operations_on_any_host():
    assert join(r"C:\proj", "src", "main.wh", style="windows") == r"C:\proj\src\main.wh"
    assert join("a", r"D:\other", style="windows") == r"D:\other"
    assert stem(r"C:\proj\src\main.wh", style="windows") == "main"
    assert ext(r"C:\proj\src\main.wh", style="windows") == ".wh"
    assert parent(r"C:\proj\src\main.wh", style="windows") == r"C:\proj\src"
    assert parent(r"C:\proj", style="windows") == "C:\\"
    assert with_ext(r"C:\proj\main.wh", "exe", style="windows") == r"C:\proj\main.exe"
    assert is_absolute(r"C:\x", style="windows") and is_absolute(r"\x", style="windows")
    assert normalize(r"C:\a\..\b", style="windows") == r"C:\b"
    # Forward slashes accepted in windows style, rendered as backslashes.
    assert join("C:/proj", "src", style="windows") == r"C:\proj\src"


def test_auto_style_detection():
    assert ext(r"a\b.wh") == ".wh"  # backslash -> windows
    assert ext("a/b.wh") == ".wh"
    assert parent(r"C:\a\b") == r"C:\a"
    assert parent("a/b/c") == "a/b"


def test_normalize_and_resolve_lexical():
    assert normalize("a/./b//c/../d", style="posix") == "a/b/d"
    assert normalize("../a", style="posix") == "../a"
    assert normalize("/", style="posix") == "/"
    assert resolve("b/./c/../d", cwd="/a", style="posix") == "/a/b/d"
    assert resolve("/x/../y", style="posix") == "/y"
    assert resolve(r"src\..\lib", cwd=r"C:\proj", style="windows") == r"C:\proj\lib"
    assert resolve(r"C:\proj\x", style="windows") == r"C:\proj\x"
    assert is_absolute("/x", style="posix") and not is_absolute("x/y", style="posix")


def test_relative_to_both_styles():
    assert relative_to("/a/b/c.txt", "/a", style="posix") == "b/c.txt"
    assert relative_to("/a/x", "/a/b", style="posix") == "../x"
    assert relative_to("/a/b", "/a/b", style="posix") == "."
    assert relative_to(r"C:\a\b\c", r"C:\a", style="windows") == r"b\c"
    assert relative_to(r"C:\a\x", r"C:\a\b", style="windows") == r"..\x"
    with pytest.raises(PathError):
        relative_to(r"D:\x", r"C:\a", style="windows")
    with pytest.raises(PathError):
        relative_to("/x", "relative", style="posix")


@pytest.mark.parametrize("bad_call", [
    lambda: join(style="posix"),
    lambda: join("", "a", style="posix"),
    lambda: join(123, style="posix"),  # type: ignore[arg-type]
    lambda: stem("", style="posix"),
    lambda: parent("a", style="plan9"),
    lambda: with_ext("/", ".wh", style="posix"),
    lambda: with_ext("a/b", 5, style="posix"),  # type: ignore[arg-type]
])
def test_invalid_inputs_raise_typed(bad_call):
    with pytest.raises(PathError):
        bad_call()


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: Windows & POSIX join/stem/ext/parent/resolve/relative_to/with_ext correct on any host")
        print("WHISP-302 PASS: std.path cross-platform path manipulation")
    raise SystemExit(rc)
