"""WHISP-654 release-signing CLI E2E and artifact tamper verification."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SIGNER = ROOT / "whisper_lang" / "tools" / "sign_release.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.sign_release import (
    generate_keypair, manifest_from_dict, sign_release, verify_release,
)


def _cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SIGNER), *map(str, args)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, timeout=20, check=False,
    )


@pytest.fixture(scope="module")
def signed_release():
    # Avoid tempfile's Windows 0700 chmod, which can create inaccessible
    # directories in the managed workspace. Keep repeatable scratch in-project.
    base = ROOT.parent / "_whisp654_release_work"
    base.mkdir(exist_ok=True)
    try:
        private_key, public_key = base / "release-private.pem", base / "release-public.pem"
        artifact = base / "application.bin"
        output = base / "dist"
        artifact_bytes = bytes(range(256)) * 16 + b"Whisper release payload\x00\xff"
        artifact.write_bytes(artifact_bytes)
        generated = _cli("keygen", private_key, public_key)
        assert generated.returncode == 0, generated.stderr
        signed = _cli("sign", private_key, output, artifact)
        assert signed.returncode == 0, signed.stderr
        manifest_path = output / "release-manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        yield {
            "base": base,
            "artifact": artifact,
            "artifact_bytes": artifact_bytes,
            "output": output,
            "private": private_key,
            "public": public_key,
            "manifest_path": manifest_path,
            "manifest": manifest,
        }
    finally:
        pass


def test_cli_sign_verify_and_byte_tamper_round_trip(signed_release):
    item = signed_release
    verify = _cli("verify", item["public"], item["manifest_path"], item["artifact"])
    assert verify.returncode == 0 and "verified=true" in verify.stdout
    original = item["artifact"].read_bytes()
    item["artifact"].write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    tampered = _cli("verify", item["public"], item["manifest_path"], item["artifact"])
    assert tampered.returncode == 1 and "verified=false" in tampered.stdout
    item["artifact"].write_bytes(original)
    restored = _cli("verify", item["public"], item["manifest_path"], item["artifact"])
    assert restored.returncode == 0 and "verified=true" in restored.stdout


def test_sha256_manifest_and_ed25519_signature_match_release_files(signed_release):
    item = signed_release
    record = item["manifest"]["files"]
    assert record == [{
        "path": "application.bin",
        "sha256": hashlib.sha256(item["artifact_bytes"]).hexdigest(),
        "size": len(item["artifact_bytes"]),
    }]
    checksums = (item["output"] / "SHA256SUMS").read_bytes()
    assert checksums == f"{record[0]['sha256']}  application.bin\n".encode("utf-8")
    assert (item["output"] / "SHA256SUMS.sig").read_bytes() == bytes.fromhex(item["manifest"]["signature_hex"])
    assert item["manifest"]["manifest_sha256"] == hashlib.sha256(checksums).hexdigest()


def test_wrong_key_and_forged_manifest_signatures_are_rejected(signed_release):
    item = signed_release
    other_private, other_public = item["base"] / "other-private.pem", item["base"] / "other-public.pem"
    generated = _cli("keygen", other_private, other_public)
    assert generated.returncode == 0, generated.stderr
    wrong_key = _cli("verify", other_public, item["manifest_path"], item["artifact"])
    assert wrong_key.returncode == 1 and "verified=false" in wrong_key.stdout

    forged_data = dict(item["manifest"])
    forged_data["signature_hex"] = "00" * 64
    forged_path = item["base"] / "forged-manifest.json"
    forged_path.write_text(json.dumps(forged_data), encoding="utf-8")
    forged = _cli("verify", item["public"], forged_path, item["artifact"])
    assert forged.returncode == 1 and "verified=false" in forged.stdout


def test_python_verifier_rejects_missing_extra_and_manifest_mutations(signed_release):
    item = signed_release
    key = generate_keypair()
    second = item["base"] / "second.bin"
    second.write_bytes(b"second signed payload")
    manifest = sign_release([item["artifact"], second], key.private_key)
    assert verify_release([item["artifact"], second], manifest, key.public_key)
    assert not verify_release([item["artifact"]], manifest, key.public_key)
    assert not verify_release([item["artifact"], second, item["manifest_path"]], manifest, key.public_key)
    altered = manifest_from_dict({
        **manifest.to_dict(), "manifest_sha256": "0" * 64,
    })
    assert not verify_release([item["artifact"], second], altered, key.public_key)


def main() -> int:
    code = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if code == 0:
        print("WHISP_654_SIGN_TEST_PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
