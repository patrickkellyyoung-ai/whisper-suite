"""WHISP-490: Static file serving & asset bundling acceptance test."""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.web.static_files import StaticFileServer, AssetBundler  # noqa: E402


def test_static_file_server_resolve():
    """Test resolving file paths with traversal protection."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "css").mkdir()
        (root / "css" / "style.css").write_text("body { color: red; }")
        (root / "js").mkdir()
        (root / "js" / "app.js").write_text("console.log('hi');")

        server = StaticFileServer(root)

        # Valid paths
        assert server.resolve_path("css/style.css") is not None
        assert server.resolve_path("js/app.js") is not None

        # Directory traversal blocked
        assert server.resolve_path("../etc/passwd") is None
        assert server.resolve_path("css/../../etc/passwd") is None

        # Non-existent file
        assert server.resolve_path("nonexistent.txt") is None


def test_static_file_server_mime_types():
    """Test MIME type detection."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "style.css").write_text("body { color: red; }")
        (root / "app.js").write_text("console.log('hi');")
        (root / "image.png").write_bytes(b"fake png")

        server = StaticFileServer(root)

        assert server.get_mime_type(Path("style.css")) == "text/css"
        assert server.get_mime_type(Path("app.js")) == "text/javascript"
        # PNG might not be detected without proper magic bytes
        mime = server.get_mime_type(Path("image.png"))
        assert mime in ("image/png", "application/octet-stream")


def test_static_file_server_serve():
    """Test serving file content."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "test.txt").write_text("hello world")

        server = StaticFileServer(root)
        result = server.serve_file("test.txt")

        assert result is not None
        content, mime = result
        assert content == b"hello world"
        assert mime == "text/plain"

        # Non-existent
        assert server.serve_file("nonexistent.txt") is None


def test_static_file_server_list_files():
    """Test listing files with MIME types."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "style.css").write_text("body {}")
        (root / "app.js").write_text("console.log();")

        server = StaticFileServer(root)
        files = server.list_files()

        assert "style.css" in files
        assert "app.js" in files
        assert files["style.css"] == "text/css"
        assert files["app.js"] == "text/javascript"


def test_asset_bundler_css():
    """Test CSS bundling."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "a.css").write_text("body { color: red; }")
        (root / "b.css").write_text("div { margin: 0; }")

        bundler = AssetBundler(root)
        bundled = bundler.bundle_css(["a.css", "b.css"])

        assert "color: red" in bundled
        assert "margin: 0" in bundled


def test_asset_bundler_js():
    """Test JS bundling."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "a.js").write_text("console.log('a');")
        (root / "b.js").write_text("console.log('b');")

        bundler = AssetBundler(root)
        bundled = bundler.bundle_js(["a.js", "b.js"])

        assert "console.log('a')" in bundled
        assert "console.log('b')" in bundled


def test_asset_bundler_url():
    """Test asset URL generation."""
    bundler = AssetBundler("/tmp")
    url = bundler.get_asset_url("style.css", "/static")
    assert url == "/static/style.css"

    url = bundler.get_asset_url("/style.css", "/static")
    assert url == "/static/style.css"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
