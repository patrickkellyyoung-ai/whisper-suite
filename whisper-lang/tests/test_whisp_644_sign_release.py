"""WHISP-644 acceptance tests: SHA-256 checksum & Ed25519 release signing."""

import json

import pytest

from whisper_lang.tools.sign_release import (
    ReleaseSigningError,
    generate_keypair,
    load_private_key,
    load_public_key,
    manifest_from_dict,
    sha256_file,
    sign_release,
    verify_release,
)


@pytest.fixture()
def artifacts(tmp_path):
    app = tmp_path / "app.exe"
    app.write_bytes(b"fake-binary" * 2000)
    lib = tmp_path / "lib.dll"
    lib.write_bytes(b"library" * 1000)
    return [app, lib]


def test_sign_and_verify_round_trip(artifacts, tmp_path):
    keypair = generate_keypair()
    manifest = sign_release(artifacts, keypair.private_key, out_dir=tmp_path / "dist")
    assert [f["path"] for f in manifest.files] == ["app.exe", "lib.dll"]
    assert verify_release(artifacts, manifest, keypair.public_key)
    sums = (tmp_path / "dist" / "SHA256SUMS").read_text()
    assert manifest.files[0]["sha256"] in sums
    assert (tmp_path / "dist" / "SHA256SUMS.sig").exists()
    on_disk = json.loads((tmp_path / "dist" / "release-manifest.json").read_text())
    assert on_disk["signature_hex"] == manifest.signature_hex


def test_signatures_are_deterministic(artifacts):
    keypair = generate_keypair()
    one = sign_release(artifacts, keypair.private_key)
    two = sign_release(list(reversed(artifacts)), keypair.private_key)
    assert one.signature_hex == two.signature_hex, "Ed25519 deterministic + sorted manifest"
    assert one.manifest_sha256 == two.manifest_sha256


def test_tampered_artifact_fails_verification(artifacts):
    keypair = generate_keypair()
    manifest = sign_release(artifacts, keypair.private_key)
    app = artifacts[0]
    original = app.read_bytes()
    app.write_bytes(b"X" + original[1:])
    assert not verify_release(artifacts, manifest, keypair.public_key)
    app.write_bytes(original)
    assert verify_release(artifacts, manifest, keypair.public_key)


def test_wrong_key_and_forged_signature_rejected(artifacts):
    keypair = generate_keypair()
    manifest = sign_release(artifacts, keypair.private_key)
    other = generate_keypair()
    assert not verify_release(artifacts, manifest, other.public_key)
    forged = manifest_from_dict({**manifest.to_dict(), "signature_hex": "00" * 64})
    assert not verify_release(artifacts, forged, keypair.public_key)


def test_missing_and_extra_artifacts_rejected(artifacts, tmp_path):
    keypair = generate_keypair()
    manifest = sign_release(artifacts, keypair.private_key)
    assert not verify_release(artifacts[:1], manifest, keypair.public_key)
    extra = tmp_path / "extra.bin"
    extra.write_bytes(b"x")
    assert not verify_release(artifacts + [extra], manifest, keypair.public_key)
    artifacts[0].unlink()
    assert not verify_release(artifacts, manifest, keypair.public_key)


def test_key_persistence_round_trip(artifacts, tmp_path):
    keypair = generate_keypair()
    priv_path = tmp_path / "release.key"
    pub_path = tmp_path / "release.pub"
    keypair.save_private(priv_path)
    keypair.save_public(pub_path)
    loaded_priv = load_private_key(priv_path)
    loaded_pub = load_public_key(pub_path)
    manifest = sign_release(artifacts, loaded_priv)
    assert verify_release(artifacts, manifest, loaded_pub)
    assert manifest.public_key_hex == keypair.public_hex


def test_bad_keys_and_inputs_rejected(tmp_path, artifacts):
    keypair = generate_keypair()
    with pytest.raises(ReleaseSigningError):
        load_private_key(tmp_path / "missing.key")
    bad = tmp_path / "bad.key"
    bad.write_bytes(b"not a pem")
    with pytest.raises(ReleaseSigningError):
        load_private_key(bad)
    with pytest.raises(ReleaseSigningError):
        load_public_key(bad)
    with pytest.raises(ReleaseSigningError):
        sign_release([], keypair.private_key)
    with pytest.raises(ReleaseSigningError):
        sign_release([tmp_path / "missing.bin"], keypair.private_key)
    dup = tmp_path / "sub"
    dup.mkdir()
    (dup / "app.exe").write_bytes(b"other")
    with pytest.raises(ReleaseSigningError, match="duplicate"):
        sign_release([artifacts[0], dup / "app.exe"], keypair.private_key)


def test_sha256_file_matches_hashlib(artifacts):
    import hashlib

    data = artifacts[0].read_bytes()
    assert sha256_file(artifacts[0]) == hashlib.sha256(data).hexdigest()
