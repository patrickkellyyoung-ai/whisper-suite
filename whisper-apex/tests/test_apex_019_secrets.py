"""APEX-019 acceptance tests: encrypted secrets store & log redaction.

Acceptance: "pytest tests/test_apex_019_secrets.py verifies redaction in
logs and round-trip secret retrieval."
"""

import json

import pytest
from cryptography.fernet import Fernet

from apex.providers.config import ProviderConfig
from apex.providers.secrets import (
    REDACTED,
    SecretStore,
    SecretStoreError,
    fingerprint_secret,
    mask_secret,
    redact_mapping,
    redact_text,
    resolve_provider_key,
    secret_ref,
)

SECRET = "sk-live-51H7exampleKEYvalue000111222333"


def make_store(tmp_path, key=None):
    return SecretStore(tmp_path / "secrets.json", key=key or Fernet.generate_key())


def test_round_trip_secret_retrieval(tmp_path):
    store = make_store(tmp_path)
    store.set("openai", SECRET)
    assert store.get("openai") == SECRET
    store.set("openai", "rotated-value-123")
    assert store.get("openai") == "rotated-value-123", "set must overwrite"


def test_plaintext_never_on_disk(tmp_path):
    store = make_store(tmp_path)
    store.set("openai", SECRET)
    store.set("anthropic", "ant-another-secret-456")
    raw = (tmp_path / "secrets.json").read_bytes()
    assert SECRET.encode() not in raw
    assert b"ant-another-secret-456" not in raw
    payload = json.loads(raw.decode())
    assert payload["version"] == 1
    assert set(payload["secrets"]) == {"openai", "anthropic"}


def test_persistence_across_instances(tmp_path):
    key = Fernet.generate_key()
    first = make_store(tmp_path, key=key)
    first.set("openai", SECRET)
    second = make_store(tmp_path, key=key)
    assert second.get("openai") == SECRET
    assert second.names() == ["openai"]


def test_wrong_key_cannot_decrypt(tmp_path):
    store = make_store(tmp_path)
    store.set("openai", SECRET)
    other = make_store(tmp_path, key=Fernet.generate_key())
    with pytest.raises(SecretStoreError) as exc:
        other.get("openai")
    assert exc.value.code == "SECRET_DECRYPT_FAILED"


def test_tampered_token_fails_authentication(tmp_path):
    key = Fernet.generate_key()
    store_path = tmp_path / "secrets.json"
    store = SecretStore(store_path, key=key)
    store.set("openai", SECRET)
    data = json.loads(store_path.read_text())
    token = data["secrets"]["openai"]["token"]
    flipped = ("A" if token[0] != "A" else "B") + token[1:]
    data["secrets"]["openai"]["token"] = flipped
    store_path.write_text(json.dumps(data))
    tampered = SecretStore(store_path, key=key)
    with pytest.raises(SecretStoreError):
        tampered.get("openai")


def test_redaction_in_logs(tmp_path):
    store = make_store(tmp_path)
    store.set("openai", SECRET)
    line = f"2026-01-01 INFO auth ok key={SECRET} model=gpt-x"
    redacted = store.redact(line)
    assert SECRET not in redacted
    assert REDACTED in redacted
    assert "model=gpt-x" in redacted


def test_redact_text_and_mapping(tmp_path):
    store = make_store(tmp_path)
    store.set("openai", SECRET)
    assert SECRET not in redact_text(f"Bearer {SECRET}", [SECRET])
    config = {
        "name": "openai",
        "api_key": SECRET,
        "nested": {"auth_token": "whatever-123", "note": f"used {SECRET} here"},
        "list": [SECRET, "plain"],
    }
    cleaned = redact_mapping(config, store=store)
    assert cleaned["api_key"] == REDACTED
    assert cleaned["nested"]["auth_token"] == REDACTED
    assert SECRET not in cleaned["nested"]["note"]
    assert cleaned["list"][0] == REDACTED
    assert cleaned["list"][1] == "plain"
    assert cleaned["name"] == "openai"


def test_redacted_export_and_mask_never_reveal_secret(tmp_path):
    store = make_store(tmp_path)
    store.set("openai", SECRET)
    exported = store.export_redacted()
    assert SECRET not in json.dumps(exported)
    assert fingerprint_secret(SECRET) in exported["openai"]
    masked = mask_secret(SECRET)
    assert SECRET not in masked
    assert masked.endswith(f"sha256:{fingerprint_secret(SECRET)})")
    assert SECRET[-4:] in masked


def test_provider_config_resolution(tmp_path):
    store = make_store(tmp_path)
    store.set("openai", SECRET)
    by_ref = ProviderConfig(name="openai", api_key=secret_ref("openai"))
    assert resolve_provider_key(by_ref, store) == SECRET
    assert SECRET not in by_ref.api_key, "config on disk carries only the reference"
    by_name = ProviderConfig(name="openai")
    assert resolve_provider_key(by_name, store) == SECRET
    literal = ProviderConfig(name="openai", api_key="legacy-literal")
    assert resolve_provider_key(literal, store) == "legacy-literal"
    missing = ProviderConfig(name="anthropic", api_key=secret_ref("anthropic"))
    assert resolve_provider_key(missing, store) is None
    assert resolve_provider_key({"name": "openai"}, store) == SECRET
    assert resolve_provider_key(None, store) is None


def test_delete_and_missing(tmp_path):
    store = make_store(tmp_path)
    store.set("openai", SECRET)
    assert "openai" in store
    assert store.delete("openai") is True
    assert store.delete("openai") is False
    assert "openai" not in store
    with pytest.raises(KeyError):
        store.get("openai")


def test_invalid_inputs_rejected(tmp_path):
    store = make_store(tmp_path)
    with pytest.raises(ValueError):
        store.set("", SECRET)
    with pytest.raises(ValueError):
        store.set("openai", "")
    with pytest.raises(SecretStoreError):
        SecretStore(tmp_path / "bad.json", key=b"not-a-fernet-key")


def test_auto_key_file_round_trip(tmp_path):
    path = tmp_path / "auto.json"
    first = SecretStore(path)
    first.set("k", SECRET)
    assert (tmp_path / "auto.json.key").exists()
    second = SecretStore(path)
    assert second.get("k") == SECRET
