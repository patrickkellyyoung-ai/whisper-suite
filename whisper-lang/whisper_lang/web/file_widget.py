"""File upload and download widgets for whisper serve."""

from __future__ import annotations

import base64
import html
import re
import sys
from pathlib import Path

if sys.path and sys.path[0].replace("\\", "/").endswith("web"):
    sys.path.pop(0)

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


class WidgetError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def safe_filename(name: str) -> str:
    cleaned = name.replace("\\", "/").split("/")[-1].strip()
    if not cleaned or cleaned in {".", ".."} or ".." in cleaned:
        raise WidgetError("name", f"unsafe filename: {name!r}")
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", cleaned):
        raise WidgetError("name", f"unsafe filename: {name!r}")
    return cleaned


def file_upload(name: str, accept: str = "") -> str:
    if not name:
        raise WidgetError("name", "upload field needs a name")
    extra = f' accept="{html.escape(accept, quote=True)}"' if accept else ""
    return f'<input type="file" name="{html.escape(name, quote=True)}"{extra}>'


def store_upload(directory: Path, filename: str, data: bytes) -> Path:
    safe = safe_filename(filename)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = (directory / safe).resolve()
    if directory.resolve() not in target.parents:
        raise WidgetError("traversal", safe)
    target.write_bytes(data)
    return target


def download_button(filename: str, data: bytes, label: str = "Download") -> str:
    safe = safe_filename(filename)
    encoded = base64.b64encode(data).decode("ascii")
    return (
        f'<a class="download" download="{html.escape(safe, quote=True)}" '
        f'href="data:application/octet-stream;base64,{encoded}">'
        f"{html.escape(label)} {html.escape(safe)}</a>"
    )


def bytes_from_button(markup: str) -> bytes:
    match = re.search(r"base64,([A-Za-z0-9+/=]+)", markup)
    if not match:
        raise WidgetError("markup", "download button has no payload")
    return base64.b64decode(match.group(1))


def main() -> None:
    markup = file_upload("doc", accept=".txt")
    if 'name="doc"' not in markup or 'accept=".txt"' not in markup:
        raise SystemExit(markup)
    if safe_filename(r"..\secret.txt") != "secret.txt":
        raise SystemExit("directory prefix was kept")
    try:
        safe_filename("..")
        raise SystemExit("bare parent accepted")
    except WidgetError as exc:
        if exc.code != "name":
            raise
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path = store_upload(Path(tmp), "notes.txt", b"hello file")
        if path.read_bytes() != b"hello file":
            raise SystemExit("stored bytes mismatch")
        button = download_button("notes.txt", path.read_bytes())
        if bytes_from_button(button) != b"hello file":
            raise SystemExit("download round-trip failed")
    print("upload=doc stored=notes.txt download=9")
    print("WHISP-478_OK")
    print("PASS")


if __name__ == "__main__":
    main()
