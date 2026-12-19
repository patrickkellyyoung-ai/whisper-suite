"""Package checksum checks and ZipSlip rejection for Whisper packages."""

from __future__ import annotations

import hashlib
import io
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class PackageSecurityError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_checksum(data: bytes, expected_hex: str) -> str:
    digest = sha256_hex(data)
    if digest != expected_hex.lower():
        raise PackageSecurityError("checksum", f"expected {expected_hex}, got {digest}")
    return digest


def _safe_member(name: str, dest: Path) -> Path:
    raw = name.replace("\\", "/")
    if raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":"):
        raise PackageSecurityError("traversal", f"absolute path: {name}")
    parts = [part for part in raw.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise PackageSecurityError("traversal", f"parent segment: {name}")
    target = (dest.joinpath(*parts)).resolve()
    root = dest.resolve()
    if target != root and root not in target.parents:
        raise PackageSecurityError("traversal", f"escapes destination: {name}")
    return target


def safe_extract(blob: bytes, dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            target = _safe_member(info.filename, dest)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(info))
            written.append(target)
    return written


def _zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name, payload in entries.items():
            archive.writestr(name, payload)
    return buf.getvalue()


def test_checksum_accepts_a_real_digest_and_rejects_a_swap():
    blob = _zip({"pkg/mod.wh": b"fn main() { 1 }\n"})
    digest = verify_checksum(blob, sha256_hex(blob))
    assert digest == hashlib.sha256(blob).hexdigest()
    try:
        verify_checksum(blob, "0" * 64)
        raise AssertionError("bad checksum accepted")
    except PackageSecurityError as exc:
        assert exc.code == "checksum"


def test_zipslip_is_rejected_and_does_not_write():
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "unpack"
        outside = Path(tmp) / "outside.txt"
        blob = _zip({"../outside.txt": b"nope", "ok/mod.wh": b"fn main() {}\n"})
        try:
            safe_extract(blob, dest)
            raise AssertionError("traversal accepted")
        except PackageSecurityError as exc:
            assert exc.code == "traversal"
        assert not outside.exists()
        assert not dest.exists() or not any(dest.rglob("*"))


def test_benign_package_extracts_inside_the_destination():
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "unpack"
        blob = _zip({"lib/math.wh": b"fn add(a, b) { a + b }\n"})
        written = safe_extract(blob, dest)
        assert written == [dest / "lib" / "math.wh"]
        assert written[0].read_bytes().startswith(b"fn add")


def main() -> None:
    test_checksum_accepts_a_real_digest_and_rejects_a_swap()
    test_zipslip_is_rejected_and_does_not_write()
    test_benign_package_extracts_inside_the_destination()
    print("checksum=enforced traversal=blocked extract=1")
    print("WHISP-164_OK")
    print("PASS")


if __name__ == "__main__":
    main()
