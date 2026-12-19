"""APEX2-042: MCP server credential & env-var vault (zero plaintext in logs).

MCP servers are launched with credentials in their environment - and env
dicts have a way of ending up in logs. This vault is the single place
those credentials live, built on the APEX-019 encrypted SecretStore:

  * Credentials are stored per server (``mcp:<server>:<env_name>``) as
    Fernet tokens - the vault file never contains a plaintext secret.
  * ``build_env(server)`` materialises the child-process environment at
    launch time (the only plaintext exit, inside the caller).
  * Status/export/log surfaces show names + SHA-256 fingerprints only.
  * ``redact(text)`` scrubs every vault secret from log lines, and
    ``redact_env(env)`` masks secret-looking keys in an env dict.
  * ``rotate(server, ...)`` replaces a credential and re-fingerprints;
    ``revoke_server`` deletes a server's whole credential set.

The vault will tell you where a credential is. It will not tell you what
it says, to anyone who did not already hold the key.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apex.providers.secrets import (  # noqa: E402
    REDACTED,
    SecretStore,
    fingerprint_secret,
    mask_secret,
)

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

_SCOPE_PREFIX = "mcp:"
_SENSITIVE_MARKERS = ("key", "token", "secret", "password", "credential", "auth")


class EnvVaultError(ValueError):
    """Malformed vault input (bad server/env names, bad env dicts)."""


def _scoped_name(server: str, env_name: str) -> str:
    if not isinstance(server, str) or not server or ":" in server or "/" in server:
        raise EnvVaultError(f"invalid MCP server name: {server!r}")
    if not isinstance(env_name, str) or not env_name or "=" in env_name or "\x00" in env_name:
        raise EnvVaultError(f"invalid env var name: {env_name!r}")
    return f"{_SCOPE_PREFIX}{server}:{env_name}"


class EnvVault:
    """Per-server credential vault over an encrypted SecretStore."""

    def __init__(self, store_or_path: Union[SecretStore, str, Path], key: Optional[bytes] = None):
        if isinstance(store_or_path, SecretStore):
            self.store = store_or_path
        else:
            self.store = SecretStore(store_or_path, key=key)

    # -- credential CRUD -------------------------------------------------------
    def set_credential(self, server: str, env_name: str, value: str) -> str:
        """Store one credential; returns its fingerprint (never the value)."""
        scoped = _scoped_name(server, env_name)
        if not isinstance(value, str) or not value:
            raise EnvVaultError("credential value must be a non-empty string")
        self.store.set(scoped, value)
        return fingerprint_secret(value)

    def get_credential(self, server: str, env_name: str) -> str:
        """Decrypt one credential - the launch-time exit point."""
        return self.store.get(_scoped_name(server, env_name))

    def has_credential(self, server: str, env_name: str) -> bool:
        return _scoped_name(server, env_name) in self.store

    def rotate(self, server: str, env_name: str, new_value: str) -> str:
        return self.set_credential(server, env_name, new_value)

    def revoke(self, server: str, env_name: str) -> bool:
        return self.store.delete(_scoped_name(server, env_name))

    def revoke_server(self, server: str) -> int:
        prefix = f"{_SCOPE_PREFIX}{server}:"
        removed = 0
        for name in self.store.names():
            if name.startswith(prefix) and self.store.delete(name):
                removed += 1
        return removed

    # -- inventories (safe to log) ----------------------------------------------
    def servers(self) -> List[str]:
        found = set()
        for name in self.store.names():
            if name.startswith(_SCOPE_PREFIX):
                rest = name[len(_SCOPE_PREFIX):]
                server, _, _ = rest.partition(":")
                found.add(server)
        return sorted(found)

    def env_names(self, server: str) -> List[str]:
        prefix = f"{_SCOPE_PREFIX}{server}:"
        return sorted(n[len(prefix):] for n in self.store.names() if n.startswith(prefix))

    def status(self, server: str) -> Dict[str, Dict[str, str]]:
        """Per-env masked fingerprints for one server. Safe to log/display."""
        result = {}
        for env_name in self.env_names(server):
            try:
                result[env_name] = mask_secret(self.get_credential(server, env_name))
            except Exception:
                result[env_name] = REDACTED
        return result

    def export_status(self) -> Dict[str, Dict[str, str]]:
        return {server: self.status(server) for server in self.servers()}

    # -- environment materialisation ---------------------------------------------
    def build_env(self, server: str, base_env: Optional[Dict[str, str]] = None, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        """Child-process environment: base (or copy of os.environ) + vault creds.

        Vault credentials for ``server`` win over base values; ``extra``
        wins last (explicit call-site values). Keys are validated env names.
        """
        import os

        env = dict(os.environ if base_env is None else base_env)
        for env_name in self.env_names(server):
            env[env_name] = self.get_credential(server, env_name)
        if extra:
            for key, value in extra.items():
                _scoped_name(server, key)
                env[key] = str(value)
        return env

    # -- redaction ---------------------------------------------------------------
    def redact(self, text: str) -> str:
        """Scrub every vault credential value from a log line."""
        return self.store.redact(text)

    @staticmethod
    def redact_env(env: Dict[str, str]) -> Dict[str, str]:
        """Mask values of secret-looking keys in an env dict."""
        result = {}
        for key, value in env.items():
            lowered = str(key).lower()
            if any(marker in lowered for marker in _SENSITIVE_MARKERS):
                result[key] = REDACTED
            else:
                result[key] = value
        return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    import tempfile

    from cryptography.fernet import Fernet

    with tempfile.TemporaryDirectory(prefix="apex2042_") as tmp:
        vault = EnvVault(SecretStore(Path(tmp) / "vault.json", key=Fernet.generate_key()))
        secret = "ghp_exampleTOKENvalue0123456789"
        vault.set_credential("github", "GITHUB_TOKEN", secret)
        vault.set_credential("github", "GH_HOST", "github.example.internal")
        check("get round-trips the credential", vault.get_credential("github", "GITHUB_TOKEN") == secret)
        raw = (Path(tmp) / "vault.json").read_bytes()
        check("plaintext never on disk", secret.encode() not in raw)
        line = vault.redact(f"launching github with {secret}")
        check("log line redacted", secret not in line and REDACTED in line)
        env = vault.build_env("github", base_env={"PATH": "/usr/bin"})
        check("build_env materializes vault creds", env.get("GITHUB_TOKEN") == secret and env.get("PATH") == "/usr/bin")
        status = json.dumps(vault.export_status())
        check("status export carries no plaintext", secret not in status)
        check("server inventory", vault.servers() == ["github"] and vault.env_names("github") == ["GH_HOST", "GITHUB_TOKEN"])
        check("revoke removes server creds", vault.revoke_server("github") == 2 and vault.servers() == [])

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"APEX2042_ENVVAULT_FAIL {failed}/{len(checks)}")
        return 1
    print(f"APEX2042_ENVVAULT_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
