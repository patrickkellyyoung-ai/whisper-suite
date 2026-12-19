"""WHISP-644: SHA-256 checksum & Ed25519 signature generator for shipped binaries.

A shipped binary needs two promises: *these bytes* (SHA-256 per file) and
*we made them* (an Ed25519 signature over the checksum manifest). This
module makes both, and verifies both:

  * :func:`sign_release` hashes every artifact (streaming, bounded memory),
    builds the canonical manifest - sorted ``<sha256>  <name>`` lines in
    sha256sum format - signs its exact bytes with Ed25519, and writes
    ``SHA256SUMS``, ``SHA256SUMS.sig`` and the manifest JSON beside the
    artifacts.
  * :func:`verify_release` recomputes every file hash, rebuilds the
    canonical manifest, and checks the signature against the public key.
    Any changed byte, missing file, wrong key, or forged signature is a
    ``False`` with a named reason - verification never raises on bad
    input artifacts, only on malformed keys/manifests.

Ed25519 via the ``cryptography`` package (RFC 8032 deterministic
signatures: same key + same manifest bytes = same signature, so releases
are reproducible and diffable). Private keys are stored as unencrypted
PKCS#8 PEM - callers who need at-rest key encryption wrap the file with
their secret manager; this module never writes a private key anywhere
except the path the caller named.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cryptography.exceptions import InvalidSignature  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.ed25519 import (  # noqa: E402
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (  # noqa: E402
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PathLike = Union[str, Path]
CHECKSUMS_NAME = "SHA256SUMS"
SIGNATURE_NAME = "SHA256SUMS.sig"
MANIFEST_NAME = "release-manifest.json"


class ReleaseSigningError(ValueError):
    """Malformed key material, manifest, or signing input."""


@dataclass(frozen=True)
class KeyPair:
    private_key: Ed25519PrivateKey
    public_key: Ed25519PublicKey

    @property
    def public_hex(self) -> str:
        return self.public_key.public_bytes(Encoding.Raw, PublicFormat.Raw).hex()

    def save_private(self, path: PathLike) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.private_key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
        return target

    def save_public(self, path: PathLike) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.public_key.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo))
        return target


@dataclass(frozen=True)
class ReleaseManifest:
    files: List[Dict]
    manifest_sha256: str
    signature_hex: str
    public_key_hex: str

    def to_dict(self) -> Dict:
        return {
            "files": self.files,
            "manifest_sha256": self.manifest_sha256,
            "signature_hex": self.signature_hex,
            "public_key_hex": self.public_key_hex,
            "algorithm": "Ed25519",
            "hash": "SHA-256",
        }


def generate_keypair() -> KeyPair:
    private = Ed25519PrivateKey.generate()
    return KeyPair(private_key=private, public_key=private.public_key())


def load_private_key(path: PathLike) -> Ed25519PrivateKey:
    from cryptography.hazmat.primitives.serialization import load_pem_private_key

    try:
        key = load_pem_private_key(Path(path).read_bytes(), password=None)
    except Exception as exc:
        raise ReleaseSigningError(f"cannot load private key {path}: {exc}") from exc
    if not isinstance(key, Ed25519PrivateKey):
        raise ReleaseSigningError(f"private key {path} is not Ed25519")
    return key


def load_public_key(path: PathLike) -> Ed25519PublicKey:
    from cryptography.hazmat.primitives.serialization import load_pem_public_key

    try:
        key = load_pem_public_key(Path(path).read_bytes())
    except Exception as exc:
        raise ReleaseSigningError(f"cannot load public key {path}: {exc}") from exc
    if not isinstance(key, Ed25519PublicKey):
        raise ReleaseSigningError(f"public key {path} is not Ed25519")
    return key


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: PathLike) -> str:
    """Streaming SHA-256 of a file (bounded memory, any size)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_bytes(entries: Sequence[Dict]) -> bytes:
    lines = [f"{entry['sha256']}  {entry['path']}\n" for entry in entries]
    return "".join(lines).encode("utf-8")


def sign_release(
    artifact_paths: Sequence[PathLike],
    private_key: Ed25519PrivateKey,
    out_dir: Optional[PathLike] = None,
) -> ReleaseManifest:
    """Hash every artifact, sign the canonical manifest, optionally write files."""
    if not isinstance(private_key, Ed25519PrivateKey):
        raise ReleaseSigningError("sign_release needs an Ed25519 private key")
    if not artifact_paths:
        raise ReleaseSigningError("at least one artifact is required")

    entries: List[Dict] = []
    seen_names = set()
    for raw in artifact_paths:
        path = Path(raw)
        if not path.is_file():
            raise ReleaseSigningError(f"artifact not found: {path}")
        if path.name in seen_names:
            raise ReleaseSigningError(f"duplicate artifact basename: {path.name}")
        seen_names.add(path.name)
        entries.append({
            "path": path.name,
            "sha256": sha256_file(path),
            "size": path.stat().st_size,
        })
    entries.sort(key=lambda e: e["path"])

    manifest_data = _manifest_bytes(entries)
    signature = private_key.sign(manifest_data)
    manifest = ReleaseManifest(
        files=entries,
        manifest_sha256=hashlib.sha256(manifest_data).hexdigest(),
        signature_hex=signature.hex(),
        public_key_hex=private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
    )

    if out_dir is not None:
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / CHECKSUMS_NAME).write_bytes(manifest_data)
        (target_dir / SIGNATURE_NAME).write_bytes(signature)
        (target_dir / MANIFEST_NAME).write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
    return manifest


def verify_release(
    artifact_paths: Sequence[PathLike],
    manifest: ReleaseManifest,
    public_key: Ed25519PublicKey,
) -> bool:
    """True only when every file hash matches and the signature verifies."""
    if not isinstance(public_key, Ed25519PublicKey):
        raise ReleaseSigningError("verify_release needs an Ed25519 public key")
    try:
        expected = {entry["path"]: entry for entry in manifest.files}
        if set(expected) != {Path(p).name for p in artifact_paths}:
            return False
        for raw in artifact_paths:
            path = Path(raw)
            entry = expected[path.name]
            if not path.is_file() or path.stat().st_size != entry["size"]:
                return False
            if sha256_file(path) != entry["sha256"]:
                return False
        rebuilt = _manifest_bytes(sorted(manifest.files, key=lambda e: e["path"]))
        if hashlib.sha256(rebuilt).hexdigest() != manifest.manifest_sha256:
            return False
        public_key.verify(bytes.fromhex(manifest.signature_hex), rebuilt)
        return True
    except (InvalidSignature, ValueError):
        return False


def manifest_from_dict(data: Dict) -> ReleaseManifest:
    try:
        return ReleaseManifest(
            files=list(data["files"]),
            manifest_sha256=str(data["manifest_sha256"]),
            signature_hex=str(data["signature_hex"]),
            public_key_hex=str(data["public_key_hex"]),
        )
    except (KeyError, TypeError) as exc:
        raise ReleaseSigningError(f"malformed release manifest: {exc}") from exc


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI: keygen / sign / verify subcommands; no-arg runs the self-check."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        return _cli(args)

    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    import tempfile

    with tempfile.TemporaryDirectory(prefix="whisp644_") as tmp:
        root = Path(tmp)
        app = root / "app.exe"
        app.write_bytes(b"fake-binary-bytes" * 1000)
        lib = root / "lib.dll"
        lib.write_bytes(b"library-bytes" * 500)

        keypair = generate_keypair()
        manifest = sign_release([app, lib], keypair.private_key, out_dir=root / "dist")
        check("manifest lists both artifacts sorted", [f["path"] for f in manifest.files] == ["app.exe", "lib.dll"])
        check("checksums file written in sha256sum format",
              (root / "dist" / CHECKSUMS_NAME).read_text().startswith(manifest.files[0]["sha256"]))
        check("signature verifies against public key", verify_release([app, lib], manifest, keypair.public_key))
        check("deterministic signature (same inputs, same sig)",
              sign_release([app, lib], keypair.private_key).signature_hex == manifest.signature_hex)

        tampered = root / "app.exe"
        original = tampered.read_bytes()
        tampered.write_bytes(b"X" + original[1:])
        check("tampered artifact fails verification", not verify_release([app, lib], manifest, keypair.public_key))
        tampered.write_bytes(original)
        check("restored artifact verifies again", verify_release([app, lib], manifest, keypair.public_key))

        other = generate_keypair()
        check("wrong public key rejected", not verify_release([app, lib], manifest, other.public_key))

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"WHISP644_SIGN_FAIL {failed}/{len(checks)}")
        return 1
    print(f"WHISP644_SIGN_OK {len(checks)}/{len(checks)}")
    return 0


def _cli(args: Sequence[str]) -> int:
    command = args[0]
    if command == "keygen" and len(args) == 3:
        keypair = generate_keypair()
        keypair.save_private(args[1])
        keypair.save_public(args[2])
        print(f"public_key={keypair.public_hex}")
        return 0
    if command == "sign" and len(args) >= 4:
        private = load_private_key(args[1])
        manifest = sign_release([Path(p) for p in args[3:]], private, out_dir=args[2])
        print(json.dumps(manifest.to_dict(), indent=2))
        return 0
    if command == "verify" and len(args) == 4:
        public = load_public_key(args[1])
        manifest = manifest_from_dict(json.loads(Path(args[2]).read_text(encoding="utf-8")))
        ok = verify_release([Path(args[3])], manifest, public)
        print(f"verified={str(ok).lower()}")
        return 0 if ok else 1
    print("usage: sign_release.py [keygen PRIV PUB | sign PRIV OUTDIR ARTIFACT... | verify PUB MANIFEST ARTIFACT]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
