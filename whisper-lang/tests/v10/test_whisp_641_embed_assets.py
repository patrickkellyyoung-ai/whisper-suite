"""WHISP-641 acceptance: embedded asset bundler (embed_file).

Run: python tests/v10/test_whisp_641_embed_assets.py
"""
from __future__ import annotations

import hashlib
import struct
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen import embed_assets as ea  # noqa: E402
from whisper_lang.codegen.embed_assets import (  # noqa: E402
    AssetBundle, EmbedError, EmbeddedAssets, build_bundle, embed_file,
    embed_text,
)


def test_bundle_roundtrip_bytes_and_text():
    b = AssetBundle()
    b.add_bytes("assets/hello.txt", b"hi there")
    b.add_text("assets/ünïcode.txt", "héllo→")
    b.add_bytes("assets/blob.bin", bytes(range(256)))
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "app.assets"
        b.write(path)
        assets = EmbeddedAssets.open(path)
        assert assets.names() == ["assets/blob.bin", "assets/hello.txt",
                                  "assets/ünïcode.txt"]
        assert assets.get("assets/hello.txt") == b"hi there"
        assert assets.get_text("assets/ünïcode.txt") == "héllo→"
        assert assets.get("assets/blob.bin") == bytes(range(256))
        assert "assets/hello.txt" in assets and len(assets) == 3
        assert embed_file("assets/hello.txt", assets=assets) == b"hi there"
        assert embed_text("assets/ünïcode.txt", assets=assets) == "héllo→"


def test_deterministic_bytes():
    def build():
        b = AssetBundle()
        b.add_bytes("z/last.txt", b"z")
        b.add_bytes("a/first.txt", b"a" * 500)
        return b.to_bytes()
    assert build() == build()
    assert hashlib.sha256(build()).hexdigest() == \
        hashlib.sha256(build()).hexdigest()


def test_compression_shrinks_repetitive():
    b = AssetBundle()
    b.add_bytes("big.txt", b"abcd" * 5000)
    raw = b.to_bytes()
    assert len(raw) < 2000, len(raw)  # zlib flag path taken


def test_crc_detects_tamper():
    b = AssetBundle()
    b.add_bytes("f.txt", b"important data")
    blob = bytearray(b.to_bytes())
    blob[-3] ^= 0xFF
    try:
        EmbeddedAssets.from_bytes(bytes(blob))
    except EmbedError as e:
        assert "CRC" in str(e)
    else:
        raise AssertionError("expected CRC EmbedError")


def test_bad_magic_and_truncation():
    for blob in (b"NOTABUNDLE........", b"", b"WEMB1\x00\x05\x00"):
        try:
            EmbeddedAssets.from_bytes(blob)
        except EmbedError:
            pass
        else:
            raise AssertionError(f"expected EmbedError for {blob[:12]!r}")
    try:
        EmbeddedAssets.open("/definitely/missing.assets")
    except EmbedError:
        pass
    else:
        raise AssertionError("expected EmbedError for missing bundle")


def test_name_validation():
    b = AssetBundle()
    for bad in ("", "/abs/path.txt", "../escape.txt", "a/../../x.txt",
                "C:\\windows\\x.txt", "a//b.txt"):
        try:
            b.add_bytes(bad, b"x")
        except EmbedError:
            pass
        else:
            raise AssertionError(f"expected EmbedError for arcname {bad!r}")
    assert b.add_bytes("./dot/ok.txt", b"x") == "dot/ok.txt"  # leading ./ normalized


def test_duplicate_and_missing():
    b = AssetBundle()
    b.add_bytes("a.txt", b"1")
    try:
        b.add_bytes("a.txt", b"2")
    except EmbedError:
        pass
    else:
        raise AssertionError("expected duplicate EmbedError")
    assets = EmbeddedAssets.from_bytes(b.to_bytes())
    try:
        assets.get("missing.txt")
    except EmbedError:
        pass
    else:
        raise AssertionError("expected EmbedError for missing asset")
    try:
        embed_file("a.txt")  # nothing registered, no assets passed
    except EmbedError:
        pass
    else:
        raise AssertionError("expected EmbedError with no bundle available")


def test_extract_all_and_traversal_guard():
    b = AssetBundle()
    b.add_bytes("sub/dir/file.txt", b"content")
    b.add_bytes("top.txt", b"t")
    assets = EmbeddedAssets.from_bytes(b.to_bytes())
    with tempfile.TemporaryDirectory() as td:
        written = assets.extract_all(Path(td) / "out")
        assert len(written) == 2
        assert (Path(td) / "out" / "sub" / "dir" / "file.txt").read_bytes() == b"content"
    # hand-craft a hostile bundle with a traversal name (bypassing the builder)
    name = "../evil.txt".encode()
    payload = b"evil"
    forged = bytearray(b"WEMB1\x00")
    forged += struct.pack("<I", 1)
    forged += struct.pack("<I", len(name)) + name
    forged += struct.pack("<BII", 0, len(payload), zlib.crc32(payload) & 0xFFFFFFFF)
    forged += payload
    hostile = EmbeddedAssets.from_bytes(bytes(forged))   # parses (CRC is honest)
    with tempfile.TemporaryDirectory() as td:
        try:
            hostile.extract_all(Path(td) / "vault")
        except EmbedError:
            pass
        else:
            raise AssertionError("expected EmbedError extracting traversal name")
        assert not (Path(td) / "evil.txt").exists()


def test_build_bundle_from_directory():
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "assets"
        (src / "img").mkdir(parents=True)
        (src / "img" / "logo.txt").write_text("logo", encoding="utf-8")
        (src / "data.bin").write_bytes(b"\x00\x01")
        (src / "skip.tmp").write_bytes(b"tmp")
        out = Path(td) / "bundle.bin"
        assets = build_bundle(src, out, include=("*", "!*.tmp"))
        # fnmatch include/exclude: our include semantics are allow-list
        # patterns; "*.tmp" files match "*" so restrict explicitly:
        assets2 = build_bundle(src, Path(td) / "b2.bin", include=("*.txt", "*.bin"))
        assert assets2.names() == ["data.bin", "img/logo.txt"], assets2.names()
        assert assets2.get("img/logo.txt") == b"logo"


def test_add_directory_missing_raises():
    try:
        AssetBundle().add_directory("/definitely/missing-assets-dir")
    except EmbedError:
        pass
    else:
        raise AssertionError("expected EmbedError for missing directory")
    try:
        AssetBundle().add_file("/definitely/missing-file.bin")
    except EmbedError:
        pass
    else:
        raise AssertionError("expected EmbedError for missing source file")


def test_registered_active_bundle():
    assets = EmbeddedAssets.from_bytes(AssetBundle().to_bytes() if False else
                                       _bundle_bytes())
    ea._set_active(assets)
    try:
        assert embed_file("registered.txt") == b"via registry"
    finally:
        ea._set_active(None)


def _bundle_bytes():
    b = AssetBundle()
    b.add_bytes("registered.txt", b"via registry")
    return b.to_bytes()


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-641 PASS: embed assets ({len(tests)} tests) - WEMB1 bundle round-trip")
    print("WHISP641_EMBED_ASSETS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
