import hashlib
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.download_lib import download_stream


def test_download_stream_file_uri():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src.bin"
        dst = Path(tmp) / "dst.bin"
        payload = b"whisper-streaming-payload" * 100
        src.write_bytes(payload)
        expected = hashlib.sha256(payload).hexdigest()

        progress_calls = []
        got_sha = download_stream(
            src.as_uri(),
            dst,
            expected_sha256=expected,
            chunk_size=256,
            on_progress=progress_calls.append,
        )
        assert got_sha == expected
        assert dst.read_bytes() == payload
        assert len(progress_calls) > 1


if __name__ == "__main__":
    test_download_stream_file_uri()
    print("WHISP-573_PASS")
