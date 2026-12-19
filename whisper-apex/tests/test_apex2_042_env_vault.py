"""APEX2-042 acceptance tests: MCP credential & env-var vault."""

import json

import pytest
from cryptography.fernet import Fernet

from apex.mcp_client.env_vault import EnvVault, EnvVaultError
from apex.providers.secrets import REDACTED, SecretStore

TOKEN = "ghp_exampleTOKENvalue0123456789"


@pytest.fixture()
def vault(tmp_path):
    store = SecretStore(tmp_path / "vault.json", key=Fernet.generate_key())
    return EnvVault(store), tmp_path


def test_set_get_round_trip(vault):
    v, _ = vault
    fp = v.set_credential("github", "GITHUB_TOKEN", TOKEN)
    assert v.get_credential("github", "GITHUB_TOKEN") == TOKEN
    assert len(fp) == 12 and TOKEN not in fp


def test_plaintext_never_on_disk(vault):
    v, tmp_path = vault
    v.set_credential("github", "GITHUB_TOKEN", TOKEN)
    v.set_credential("blender", "BLENDER_API_KEY", "blend-secret-987")
    raw = (tmp_path / "vault.json").read_bytes()
    assert TOKEN.encode() not in raw
    assert b"blend-secret-987" not in raw


def test_log_redaction(vault):
    v, _ = vault
    v.set_credential("github", "GITHUB_TOKEN", TOKEN)
    line = f"2026 INFO launching mcp github token={TOKEN} host=example"
    redacted = v.redact(line)
    assert TOKEN not in redacted
    assert REDACTED in redacted
    assert "host=example" in redacted


def test_build_env_precedence(vault):
    v, _ = vault
    v.set_credential("github", "GITHUB_TOKEN", TOKEN)
    env = v.build_env("github", base_env={"GITHUB_TOKEN": "stale", "PATH": "/bin"})
    assert env["GITHUB_TOKEN"] == TOKEN, "vault credential beats base env"
    assert env["PATH"] == "/bin"
    overridden = v.build_env("github", base_env={}, extra={"GITHUB_TOKEN": "explicit"})
    assert overridden["GITHUB_TOKEN"] == "explicit", "explicit extra wins last"


def test_status_export_never_reveals(vault):
    v, _ = vault
    v.set_credential("github", "GITHUB_TOKEN", TOKEN)
    exported = v.export_status()
    assert TOKEN not in json.dumps(exported)
    assert "github" in exported and "GITHUB_TOKEN" in exported["github"]
    assert exported["github"]["GITHUB_TOKEN"].startswith("***")


def test_redact_env_masks_sensitive_keys():
    env = {
        "GITHUB_TOKEN": TOKEN,
        "API_KEY": "abc123",
        "MY_PASSWORD": "hunter2",
        "PLAIN_HOST": "example.internal",
        "PATH": "/usr/bin",
    }
    cleaned = EnvVault.redact_env(env)
    assert cleaned["GITHUB_TOKEN"] == REDACTED
    assert cleaned["API_KEY"] == REDACTED
    assert cleaned["MY_PASSWORD"] == REDACTED
    assert cleaned["PLAIN_HOST"] == "example.internal"
    assert cleaned["PATH"] == "/usr/bin"


def test_servers_are_isolated(vault):
    v, _ = vault
    v.set_credential("github", "TOKEN", "gh-secret")
    v.set_credential("blender", "TOKEN", "blend-secret")
    assert v.servers() == ["blender", "github"]
    assert v.get_credential("github", "TOKEN") == "gh-secret"
    assert v.get_credential("blender", "TOKEN") == "blend-secret"
    assert v.revoke_server("github") == 1
    assert v.servers() == ["blender"]
    assert v.get_credential("blender", "TOKEN") == "blend-secret"


def test_rotate_and_revoke(vault):
    v, _ = vault
    v.set_credential("s", "KEY", "old-value")
    fp_old = v.status("s")["KEY"]
    v.rotate("s", "KEY", "new-value")
    assert v.get_credential("s", "KEY") == "new-value"
    assert v.status("s")["KEY"] != fp_old
    assert v.revoke("s", "KEY") is True
    assert v.revoke("s", "KEY") is False
    assert not v.has_credential("s", "KEY")


def test_invalid_names_rejected(vault):
    v, _ = vault
    with pytest.raises(EnvVaultError):
        v.set_credential("", "TOKEN", TOKEN)
    with pytest.raises(EnvVaultError):
        v.set_credential("bad:name", "TOKEN", TOKEN)
    with pytest.raises(EnvVaultError):
        v.set_credential("srv", "BAD=NAME", TOKEN)
    with pytest.raises(EnvVaultError):
        v.set_credential("srv", "TOKEN", "")
    with pytest.raises(EnvVaultError):
        v.build_env("srv", base_env={}, extra={"BAD=KEY": "x"})


def test_persistence_across_instances(tmp_path):
    key = Fernet.generate_key()
    path = tmp_path / "vault.json"
    EnvVault(SecretStore(path, key=key)).set_credential("github", "GITHUB_TOKEN", TOKEN)
    reopened = EnvVault(SecretStore(path, key=key))
    assert reopened.get_credential("github", "GITHUB_TOKEN") == TOKEN
    assert reopened.env_names("github") == ["GITHUB_TOKEN"]
