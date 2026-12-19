"""Static file serving & asset bundling for `whisper serve`."""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path
from typing import Dict, Optional


class StaticFileServer:
    """Serve static files from a directory with MIME type detection."""

    def __init__(self, root_dir: str | Path):
        self.root_dir = Path(root_dir).resolve()
        self.mime_types = mimetypes.MimeTypes()

    def resolve_path(self, url_path: str) -> Optional[Path]:
        """Resolve a URL path to a file path, preventing directory traversal."""
        # Remove leading slash and normalize
        clean_path = url_path.lstrip("/")
        # Prevent directory traversal
        if ".." in clean_path:
            return None

        target = (self.root_dir / clean_path).resolve()

        # Ensure target is within root_dir
        try:
            target.relative_to(self.root_dir)
        except ValueError:
            return None

        if target.is_file():
            return target
        return None

    def get_mime_type(self, file_path: Path) -> str:
        """Get MIME type for a file."""
        mime_type, _ = self.mime_types.guess_type(str(file_path))
        return mime_type or "application/octet-stream"

    def serve_file(self, url_path: str) -> Optional[tuple[bytes, str]]:
        """Serve a file, returning (content, mime_type) or None if not found."""
        file_path = self.resolve_path(url_path)
        if file_path is None:
            return None

        content = file_path.read_bytes()
        mime_type = self.get_mime_type(file_path)
        return content, mime_type

    def list_files(self, subdir: str = "") -> Dict[str, str]:
        """List files in a directory with their MIME types."""
        dir_path = self.root_dir / subdir if subdir else self.root_dir
        if not dir_path.is_dir():
            return {}

        result = {}
        for file_path in dir_path.rglob("*"):
            if file_path.is_file():
                rel_path = str(file_path.relative_to(self.root_dir))
                result[rel_path] = self.get_mime_type(file_path)
        return result


class AssetBundler:
    """Bundle assets for static serving."""

    def __init__(self, root_dir: str | Path):
        self.root_dir = Path(root_dir).resolve()

    def bundle_css(self, files: list[str]) -> str:
        """Bundle multiple CSS files into one."""
        bundled = []
        for file_path in files:
            full_path = self.root_dir / file_path
            if full_path.is_file():
                bundled.append(full_path.read_text(encoding="utf-8"))
        return "\n".join(bundled)

    def bundle_js(self, files: list[str]) -> str:
        """Bundle multiple JS files into one."""
        bundled = []
        for file_path in files:
            full_path = self.root_dir / file_path
            if full_path.is_file():
                bundled.append(full_path.read_text(encoding="utf-8"))
        return "\n".join(bundled)

    def get_asset_url(self, file_path: str, base_url: str = "/static") -> str:
        """Get URL for a static asset."""
        return f"{base_url.rstrip('/')}/{file_path.lstrip('/')}"


__all__ = ["StaticFileServer", "AssetBundler"]
