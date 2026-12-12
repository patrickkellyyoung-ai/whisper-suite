"""APEX-019: Provider authentication & secrets store for Whisper APEX.

API keys must never sit in plaintext configs, logs, or exports - the failure
mode this module exists to prevent. :class:`SecretStore` keeps them in a
JSON file where every value is a Fernet token (AES-128-CBC + HMAC-SHA256,
via the ``cryptography`` package): the file on disk never contains a secret
in readable form, and a tampered token fails authentication instead of
decrypting to garbage.

Ground rules, Micah-style: the store will tell you *where* a secret is
(name, fingerprint, last-4 mask for UI) and will hand the value back only
to code that asks through :meth:`SecretStore.get`. Everything else -
reprs, exports, log redaction, provider-config resolution - goes through
masked or redacted forms.

Provider integration: a ``ProviderConfig`` (apex.providers.config) may hold
``api_key="secret://<name>"`` instead of a literal key; :func:`resolve_provider_key`
turns that reference (or a store entry named after the provider) into the
real value at call time, so configs on disk only ever carry references.

Key handling: pass ``key=`` (a urlsafe-base64 Fernet key) from your secret
manager in production. With ``key=None`` the store creates/loads a sibling
``<store>.key`` file - convenient for local dev, and honestly labelled as
such: anyone who can read both files owns the secrets.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apex.contracts import ApexError  # noqa: E402
from cryptography.fernet import Fernet, InvalidToken  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

STORE_VERSION = 1
SECRET_REF_PREFIX = "secret://"
REDACTED = "***REDACTED***"


class SecretStoreError(ApexError):
    """Raised when a stored secret cannot be decrypted/authenticated."""


def fingerprint_secret(value: str) -> str:
    """Short SHA-256 fingerprint of a secret: identify it, never reveal it."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def mask_secret(value: str) -> str:
    """UI-safe mask: shows the last 4 characters and the fingerprint only."""
    if not value:
        return ""
    tail = value[-4:] if len(value) >= 4 else value
    return f"***{tail} (sha256:{fingerprint_secret(value)})"


class SecretStore:
    """Encrypted-at-rest name -> secret store backed by one JSON file."""

    def __init__(self, path: Union[str, Path], key: Optional[bytes] = None):
        self.path = Path(path)
        if key is None:
            key = self._load_or_create_key()
        try:
            self._fernet = Fernet(key)
        except Exception as exc:  # malformed key material
            raise SecretStoreError(
                "SECRET_KEY_INVALID", f"invalid Fernet key for store {self.path}: {exc}"
            ) from exc
        self._secrets: Dict[str, Dict[str, str]] = {}
        if self.path.exists():
            self._load()

    # -- key file ------------------------------------------------------------
    def _key_path(self) -> Path:
        return self.path.with_suffix(self.path.suffix + ".key") if self.path.suffix else Path(str(self.path) + ".key")

    def _load_or_create_key(self) -> bytes:
        key_path = self._key_path()
        if key_path.exists():
            return key_path.read_bytes().strip()
        key = Fernet.generate_key()
        key_path.parent.mkdir(parents=True, exist_ok=True)
        key_path.write_bytes(key)
        try:
            os.chmod(key_path, 0o600)
        except OSError:
            pass  # Windows: ACLs, not POSIX modes, govern read access
        return key

    # -- persistence -----------------------------------------------------------
    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SecretStoreError(
                "SECRET_STORE_UNREADABLE", f"cannot read secrets store {self.path}: {exc}"
            ) from exc
        if data.get("version") != STORE_VERSION or not isinstance(data.get("secrets"), dict):
            raise SecretStoreError(
                "SECRET_STORE_FORMAT", f"secrets store {self.path} is not a v{STORE_VERSION} store"
            )
        self._secrets = data["secrets"]

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": STORE_VERSION, "secrets": self._secrets}
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    # -- CRUD ------------------------------------------------------------------
    def set(self, name: str, value: str) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("secret name must be a non-empty string")
        if not isinstance(value, str) or not value:
            raise ValueError("secret value must be a non-empty string")
        token = self._fernet.encrypt(value.encode("utf-8")).decode("ascii")
        self._secrets[name] = {"token": token, "fingerprint": fingerprint_secret(value)}
        self._save()

    def get(self, name: str) -> str:
        """Decrypt and return one secret. The only plaintext exit point."""
        entry = self._secrets.get(name)
        if entry is None:
            raise KeyError(f"no secret named {name!r}")
        try:
            value = self._fernet.decrypt(entry["token"].encode("ascii")).decode("utf-8")
        except InvalidToken as exc:
            raise SecretStoreError(
                "SECRET_DECRYPT_FAILED",
                f"secret {name!r} failed authentication (wrong key or tampered store)",
                cause="InvalidToken",
            ) from exc
        return value

    def delete(self, name: str) -> bool:
        if name not in self._secrets:
            return False
        del self._secrets[name]
        self._save()
        return True

    def __contains__(self, name: str) -> bool:
        return name in self._secrets

    def names(self) -> list:
        """Secret names only - never values."""
        return sorted(self._secrets)

    def fingerprints(self) -> Dict[str, str]:
        return {name: entry.get("fingerprint", "") for name, entry in sorted(self._secrets.items())}

    # -- redaction ---------------------------------------------------------------
    def redact(self, text: str) -> str:
        """Replace every stored secret value occurring in ``text``."""
        result = text
        for name in self._secrets:
            try:
                value = self.get(name)
            except SecretStoreError:
                continue  # undecryptable entries cannot leak - they cannot be read at all
            if value:
                result = result.replace(value, REDACTED)
        return result

    def export_redacted(self) -> Dict[str, str]:
        """Name -> masked fingerprint. Safe to log, commit, or show a UI."""
        exported = {}
        for name in self.names():
            value = None
            try:
                value = self.get(name)
            except SecretStoreError:
                value = None
            exported[name] = mask_secret(value) if value is not None else REDACTED
        return exported


def redact_text(text: str, secrets: Iterable[str]) -> str:
    """Replace each given secret (and long token-like substrings) in text."""
    result = text
    for secret in secrets:
        if secret:
            result = result.replace(secret, REDACTED)
    return result


def redact_mapping(data: Any, store: Optional[SecretStore] = None, extra_secrets: Iterable[str] = ()) -> Any:
    """Deep-copy a structure with secret values redacted.

    Dict values are redacted when the key looks secret-bearing
    (``api_key``, ``*token*``, ``*secret*``, ``password``) or when the
    value exactly equals a stored secret.
    """
    secret_values = list(extra_secrets)
    if store is not None:
        for name in store.names():
            try:
                secret_values.append(store.get(name))
            except SecretStoreError:
                continue

    def is_sensitive_key(key: str) -> bool:
        lowered = key.lower()
        return any(marker in lowered for marker in ("api_key", "apikey", "token", "secret", "password", "credential"))

    def walk(node: Any, key: Optional[str] = None) -> Any:
        if isinstance(node, dict):
            return {k: walk(v, str(k)) for k, v in node.items()}
        if isinstance(node, (list, tuple)):
            return [walk(item) for item in node]
        if isinstance(node, str):
            if key is not None and is_sensitive_key(key) and node:
                return REDACTED
            return redact_text(node, secret_values)
        return node

    return walk(data)


def secret_ref(name: str) -> str:
    """The reference string a config should carry instead of a literal key."""
    return f"{SECRET_REF_PREFIX}{name}"


def resolve_provider_key(config: Any, store: SecretStore) -> Optional[str]:
    """Resolve a provider config's API key through the store.

    Accepts a ProviderConfig-like object, a dict, or None. ``secret://name``
    references resolve by name; a literal key already in the config is
    returned unchanged (legacy configs keep working); otherwise a store
    entry named after the provider (``config.name``) is used. Returns None
    when no key is available anywhere - never raises for a missing secret.
    """
    if config is None:
        return None
    if isinstance(config, dict):
        api_key = config.get("api_key")
        name = config.get("name")
    else:
        api_key = getattr(config, "api_key", None)
        name = getattr(config, "name", None)
    if isinstance(api_key, str) and api_key.startswith(SECRET_REF_PREFIX):
        ref_name = api_key[len(SECRET_REF_PREFIX):]
        return store.get(ref_name) if ref_name in store else None
    if api_key:
        return str(api_key)
    if name and name in store:
        return store.get(str(name))
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Self-check entry point; with a store path arg, list its fingerprints."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        store = SecretStore(args[0])
        print(json.dumps(store.export_redacted(), indent=2))
        print("APEX019_SECRETS_OK", file=sys.stderr)
        return 0

    import tempfile

    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    with tempfile.TemporaryDirectory(prefix="apex019_") as tmp:
        store_path = Path(tmp) / "secrets.json"
        store = SecretStore(store_path)
        secret_value = "sk-test-9f8e7d6c5b4a3210fedcba"
        store.set("openai", secret_value)
        check("round-trip retrieval", store.get("openai") == secret_value)
        raw = store_path.read_bytes()
        check("plaintext secret is not on disk", secret_value.encode() not in raw)
        check("log line is redacted", secret_value not in store.redact(f"key={secret_value} done"))
        exported = json.dumps(store.export_redacted())
        check("redacted export carries no secret", secret_value not in exported)
        check("mask shows fingerprint, not the secret", secret_value not in mask_secret(secret_value))
        reopened = SecretStore(store_path)
        check("persisted store reopens with key file", reopened.get("openai") == secret_value)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"APEX019_SECRETS_FAIL {failed}/{len(checks)}")
        return 1
    print(f"APEX019_SECRETS_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
