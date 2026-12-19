"""`wh publish` packager: deterministic tarball, SHA-256 checksum, Ed25519 signature (WHISP2-126).

publish(src_dir, out_dir, key_path) does the following:

  1. reads whisper.toml (name, version) and checks both (lowercase name, MAJOR.MINOR.PATCH);
  2. writes <name>-<version>.tar.gz with fixed metadata (sorted entries, mtime 0,
     uid/gid 0, no user names, gzip mtime 0), so the same source always gives the same bytes;
  3. writes <archive>.sha256 in the `sha256sum` format;
  4. signs the archive bytes with the Ed25519 key in key_path and writes <archive>.sig
     (JSON: algorithm, public key, signature).

verify(archive, sha_file, sig_file) recomputes the checksum and checks the signature
against the public key recorded in the .sig file, or against an expected key if given.

The signing key is the publisher's own key, not the Agora seal key. A key file holds a
raw 32-byte Ed25519 seed. generate_key(path) creates one.

Deliverable: whisper_lang/ecosystem/wh_publish.py
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Optional

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

NAME_RE = re.compile(r"^[a-z][a-z0-9_-]*$")
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
MANIFEST = "whisper.toml"
ALGORITHM = "ed25519"


class PublishError(ValueError):
    pass


def read_manifest(src_dir: str | Path) -> dict[str, str]:
    path = Path(src_dir) / MANIFEST
    if not path.is_file():
        raise PublishError(f"no {MANIFEST} in {src_dir}")
    if tomllib is None:
        raise PublishError("tomllib unavailable (needs Python 3.11+)")
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise PublishError(f"{MANIFEST} is not valid TOML: {exc}") from exc
    pkg = data.get("package", data)
    name, version = pkg.get("name"), pkg.get("version")
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise PublishError(f"invalid package name {name!r}")
    if not isinstance(version, str) or not VERSION_RE.match(version):
        raise PublishError(f"version must be MAJOR.MINOR.PATCH, got {version!r}")
    return {"name": name, "version": version}


def _tar_members(src: Path) -> list[Path]:
    files = []
    for f in sorted(src.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(src).as_posix()
        if any(part.startswith(".") for part in rel.split("/")):
            continue
        files.append(f)
    return files


def build_archive(src_dir: str | Path, out_path: str | Path) -> bytes:
    """Write a deterministic .tar.gz of src_dir and return its bytes."""
    src = Path(src_dir)
    meta = read_manifest(src)
    root = f"{meta['name']}-{meta['version']}"
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for f in _tar_members(src):
                rel = f.relative_to(src).as_posix()
                info = tar.gettarinfo(str(f), arcname=f"{root}/{rel}")
                info.mtime = 0
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mode = 0o644
                with f.open("rb") as fh:
                    tar.addfile(info, fh)
    data = buf.getvalue()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return data


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def generate_key(path: str | Path) -> Ed25519PublicKey:
    """Create an Ed25519 signing key (raw 32-byte seed) at path. Refuses to overwrite."""
    p = Path(path)
    if p.exists():
        raise PublishError(f"key file already exists: {p}")
    key = Ed25519PrivateKey.generate()
    seed = key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                             serialization.NoEncryption())
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(seed)
    return key.public_key()


def _load_key(path: str | Path) -> Ed25519PrivateKey:
    seed = Path(path).read_bytes()
    if len(seed) != 32:
        raise PublishError("signing key file must hold a 32-byte Ed25519 seed")
    return Ed25519PrivateKey.from_private_bytes(seed)


def public_key_hex(key: Ed25519PrivateKey) -> str:
    return key.public_key().public_bytes(serialization.Encoding.Raw,
                                         serialization.PublicFormat.Raw).hex()


def publish(src_dir: str | Path, out_dir: str | Path, key_path: str | Path) -> dict[str, Any]:
    """Package, checksum and sign src_dir. Returns the artifact paths and identity."""
    meta = read_manifest(src_dir)
    stem = f"{meta['name']}-{meta['version']}"
    out = Path(out_dir)
    archive = out / f"{stem}.tar.gz"
    data = build_archive(src_dir, archive)
    digest = sha256_hex(data)
    sha_path = out / f"{stem}.tar.gz.sha256"
    sha_path.write_text(f"{digest}  {archive.name}\n", encoding="utf-8")

    key = _load_key(key_path)
    signature = key.sign(data).hex()
    sig_path = out / f"{stem}.tar.gz.sig"
    sig_path.write_text(json.dumps({
        "algorithm": ALGORITHM,
        "archive": archive.name,
        "sha256": digest,
        "public_key": public_key_hex(key),
        "signature": signature,
    }, indent=2) + "\n", encoding="utf-8")
    return {"name": meta["name"], "version": meta["version"], "archive": str(archive),
            "sha256_file": str(sha_path), "sig_file": str(sig_path), "sha256": digest,
            "public_key": public_key_hex(key)}


def verify(archive: str | Path, sha_file: str | Path, sig_file: str | Path,
           expected_public_key: Optional[str] = None) -> bool:
    """True only if the checksum matches and the signature verifies. Raises PublishError otherwise."""
    data = Path(archive).read_bytes()
    recorded = Path(sha_file).read_text(encoding="utf-8").split()[0]
    if sha256_hex(data) != recorded:
        raise PublishError("checksum mismatch: archive does not match .sha256")
    sig = json.loads(Path(sig_file).read_text(encoding="utf-8"))
    if sig.get("algorithm") != ALGORITHM:
        raise PublishError(f"unsupported signature algorithm {sig.get('algorithm')!r}")
    if sig.get("sha256") != recorded:
        raise PublishError("signature file refers to a different checksum")
    pub_hex = sig["public_key"]
    if expected_public_key is not None and pub_hex != expected_public_key:
        raise PublishError("signature was made by an unexpected key")
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex)).verify(
            bytes.fromhex(sig["signature"]), data)
    except (InvalidSignature, ValueError) as exc:
        raise PublishError("signature does not verify") from exc
    return True


def _selftest() -> int:
    with tempfile.TemporaryDirectory(prefix="wh_publish_selftest_") as d:
        src = Path(d) / "pkg"
        (src / "src").mkdir(parents=True)
        (src / MANIFEST).write_text('[package]\nname = "demo-lib"\nversion = "1.2.3"\n', encoding="utf-8")
        (src / "src" / "main.wh").write_text("fn main():\n    return true\n", encoding="utf-8")
        generate_key(Path(d) / "key.bin")
        out = publish(src, Path(d) / "dist", Path(d) / "key.bin")
        assert verify(out["archive"], out["sha256_file"], out["sig_file"])
        print("WH_PUBLISH_SELFTEST_OK: publish, checksum and signature round trip")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args == ["--selftest"]:
        return _selftest()
    if len(args) == 4 and args[0] == "publish":
        info = publish(args[1], args[2], args[3])
        print(f"published {info['archive']} sha256={info['sha256']}")
        return 0
    print("usage: wh_publish.py [--selftest] | publish SRC OUT_DIR KEY_FILE")
    return 2


if __name__ == "__main__":
    sys.exit(main())
