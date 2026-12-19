import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.file_widget import (
    WidgetError, bytes_from_button, download_button, file_upload, safe_filename, store_upload,
)


def test_upload_markup_and_safe_store():
    markup = file_upload("doc", accept=".txt")
    assert 'type="file"' in markup
    assert 'name="doc"' in markup
    assert 'accept=".txt"' in markup
    with tempfile.TemporaryDirectory() as tmp:
        path = store_upload(Path(tmp), "notes.txt", b"hello file")
        assert path.name == "notes.txt"
        assert path.read_bytes() == b"hello file"


def test_parent_path_is_stripped_and_bare_dotdot_is_rejected():
    assert safe_filename(r"..\secret.txt") == "secret.txt"
    try:
        safe_filename("..")
        raise AssertionError("bare parent accepted")
    except WidgetError as exc:
        assert exc.code == "name"


def test_download_button_round_trip():
    button = download_button("notes.txt", b"hello file")
    assert 'download="notes.txt"' in button
    assert bytes_from_button(button) == b"hello file"
