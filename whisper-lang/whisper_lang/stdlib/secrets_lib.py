"""WHISP-335: std.secrets - API keys from env or an encrypted local vault.

Secrets never leak through stringification: :class:`SecretStr` renders
as ``***`` in ``str``/``repr``/``format``/f-strings (including inside
dicts, lists, and dataclass reprs that embed it), and :func:`redact`
scrubs raw secret values out of log text and nested structures.

Two sources, one type:

* environment - :func:`load_from_env` / :class:`EnvVault` wrap
  ``os.environ`` reads in :class:`SecretStr` (missing key -> ``Err``).
* encrypted vault - :class:`Vault` persists a key->secret map to a
  JSON file encrypted with a passphrase-derived key
  (PBKDF2-HMAC-SHA256, 200k iterations; an HMAC counter keystream XOR
  cipher with an encrypt-then-MAC integrity tag, stdlib-only so the
  module has zero third-party dependencies). The plaintext secret
  never appears in the file; a wrong passphrase or any tampering
  fails the MAC check and returns ``Err`` instead of garbage.

>>> vault = Vault.create(path, "passphrase")
... vault.set("openai", "sk-...").is_ok()
True
>>> vault.get("openai")          # Ok(SecretStr(***)), .reveal() -> "sk-..."
>>> repr(vault.get("openai").value)
'SecretStr(***)'
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets as _secrets
import struct
from pathlib import Path
from typing import Any, Mapping, Optional, Union

from whisper_lang.stdlib.fs import Err, FsError, Ok

__all__ = [
    "SecretStr", "EnvVault", "Vault", "load_from_env", "resolve",
    "redact", "redact_obj", "generate", "VaultError",
]

_REDACTED = "***"
_ITERATIONS = 200_000
_SALT_LEN = 16
_NONCE_LEN = 16
_KEY_LEN = 64  # 32B encryption key + 32B MAC key


class VaultError(FsError):
    """FsError-shaped vault failure (kept FsError-compatible for Result)."""


class SecretStr:
    """A secret string that cannot leak via str/repr/format/containers."""

    __slots__ = ("_value",)

    def __init__(self, value: Any):
        if isinstance(value, SecretStr):
            value = value._value
        if not isinstance(value, str):
            value = str(value)
        self._value = value

    # -- redacted rendering, everywhere --
    def __repr__(self) -> str:
        return f"{type(self).__name__}({_REDACTED})"

    def __str__(self) -> str:
        return _REDACTED

    def __format__(self, spec: str) -> str:
        return _REDACTED

    # -- explicit access only --
    def reveal(self) -> str:
        """Return the raw secret. The ONLY sanctioned way out."""
        return self._value

    get_secret_value = reveal

    def __bool__(self) -> bool:
        return bool(self._value)

    def __len__(self) -> int:
        return len(self._value)

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, SecretStr):
            other = other._value
        if isinstance(other, str):
            return hmac.compare_digest(self._value, other)
        return NotImplemented

    def __hash__(self) -> int:
        # Hashing is structural (dict keys); values still never render.
        return hash(self._value)

    def matches(self, candidate: Any) -> bool:
        """Constant-time check of a candidate against this secret."""
        if isinstance(candidate, SecretStr):
            candidate = candidate._value
        return isinstance(candidate, str) and hmac.compare_digest(self._value, candidate)


def _raw(value: Any) -> Optional[str]:
    return value._value if isinstance(value, SecretStr) else (
        value if isinstance(value, str) else None)


def generate(nbytes: int = 32) -> SecretStr:
    """Generate a fresh random secret (urlsafe token)."""
    return SecretStr(_secrets.token_urlsafe(nbytes))


def redact(text: Any, *secrets: Any) -> str:
    """Replace every occurrence of each secret's raw value in ``text`` with ***."""
    if isinstance(text, SecretStr):
        return _REDACTED
    out = str(text)
    for s in secrets:
        raw = _raw(s)
        if raw:
            out = out.replace(raw, _REDACTED)
    return out


def redact_obj(obj: Any, *secrets: Any) -> Any:
    """Deep-copy a structure replacing any string containing a secret."""
    raws = [r for r in (_raw(s) for s in secrets) if r]
    if isinstance(obj, SecretStr):
        return _REDACTED
    if isinstance(obj, str):
        out = obj
        for r in raws:
            out = out.replace(r, _REDACTED)
        return out
    if isinstance(obj, dict):
        return {redact_obj(k, *secrets): redact_obj(v, *secrets) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(redact_obj(v, *secrets) for v in obj)
    return obj


# --------------------------------------------------------------------------
# Environment source
# --------------------------------------------------------------------------
def load_from_env(name: str, env: Optional[Mapping] = None):
    """``Ok(SecretStr)`` from the environment, or ``Err`` if unset/empty."""
    source = os.environ if env is None else env
    value = source.get(name)
    if value is None or value == "":
        return Err(FsError("ENOENT", f"environment variable {name!r} is not set"))
    return Ok(SecretStr(value))


class EnvVault:
    """Read-only mapping view over an environ dict; repr shows names only."""

    def __init__(self, env: Optional[Mapping] = None):
        self._env = os.environ if env is None else env

    def get(self, name: str):
        return load_from_env(name, self._env)

    def __contains__(self, name: str) -> bool:
        return bool(self._env.get(name))

    def keys(self) -> list:
        return sorted(k for k, v in self._env.items() if v)

    def __repr__(self) -> str:
        return f"EnvVault(keys={self.keys()!r})"


# --------------------------------------------------------------------------
# Encrypted vault (stdlib-only: PBKDF2 + HMAC keystream, encrypt-then-MAC)
# --------------------------------------------------------------------------
def _derive(passphrase: str, salt: bytes) -> tuple:
    dk = hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), salt,
                             _ITERATIONS, dklen=_KEY_LEN)
    return dk[:32], dk[32:]


def _keystream_xor(key: bytes, nonce: bytes, data: bytes) -> bytes:
    out = bytearray(len(data))
    counter = 0
    offset = 0
    while offset < len(data):
        block = hmac.new(key, nonce + struct.pack(">Q", counter), hashlib.sha256).digest()
        chunk = data[offset:offset + 32]
        for i, b in enumerate(chunk):
            out[offset + i] = b ^ block[i]
        offset += 32
        counter += 1
    return bytes(out)


def _mac(mac_key: bytes, salt: bytes, nonce: bytes, ct: bytes) -> bytes:
    return hmac.new(mac_key, b"whisp-vault-v1" + salt + nonce + ct, hashlib.sha256).digest()


class Vault:
    """Passphrase-encrypted key->secret store persisted as one JSON file.

    ``Vault.create(path, passphrase)`` starts empty and writes the file;
    ``Vault.open(path, passphrase)`` decrypts an existing one. Instance
    mutations are in memory until :meth:`persist` is called.
    """

    def __init__(self, path: Union[str, Path], passphrase: str, data: dict):
        self._path = Path(path)
        self._passphrase = passphrase
        self._data = dict(data)

    # -- constructors --
    @classmethod
    def create(cls, path: Union[str, Path], passphrase: str) -> "Vault":
        vault = cls(path, passphrase, {})
        vault.persist()
        return vault

    @classmethod
    def open(cls, path: Union[str, Path], passphrase: str):
        """``Ok(Vault)`` or ``Err`` (missing file / bad passphrase / tampered)."""
        p = Path(path)
        try:
            blob = json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return Err(FsError("ENOENT", f"vault file not found: {p}"))
        except (OSError, json.JSONDecodeError) as exc:
            return Err(FsError("EIO", f"cannot read vault: {exc}"))
        try:
            salt = base64.b64decode(blob["salt"])
            nonce = base64.b64decode(blob["nonce"])
            ct = base64.b64decode(blob["ciphertext"])
            tag = base64.b64decode(blob["mac"])
        except (KeyError, TypeError, ValueError) as exc:
            return Err(FsError("EFORMAT", f"malformed vault file: {exc}"))
        enc_key, mac_key = _derive(passphrase, salt)
        if not hmac.compare_digest(_mac(mac_key, salt, nonce, ct), tag):
            return Err(FsError("EAUTH", "vault MAC mismatch (wrong passphrase or tampered file)"))
        try:
            plain = _keystream_xor(enc_key, nonce, ct)
            data = json.loads(plain.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return Err(FsError("EFORMAT", f"vault decryption failed: {exc}"))
        if not isinstance(data, dict):
            return Err(FsError("EFORMAT", "vault payload is not an object"))
        return Ok(cls(p, passphrase, data))

    # -- persistence --
    def persist(self) -> bool:
        """Encrypt and write the in-memory map. Returns True on success."""
        salt = os.urandom(_SALT_LEN)
        nonce = os.urandom(_NONCE_LEN)
        enc_key, mac_key = _derive(self._passphrase, salt)
        plain = json.dumps(self._data, sort_keys=True).encode("utf-8")
        ct = _keystream_xor(enc_key, nonce, plain)
        blob = {
            "format": "whisp-vault-v1",
            "kdf": "pbkdf2-hmac-sha256",
            "iterations": _ITERATIONS,
            "salt": base64.b64encode(salt).decode("ascii"),
            "nonce": base64.b64encode(nonce).decode("ascii"),
            "ciphertext": base64.b64encode(ct).decode("ascii"),
            "mac": base64.b64encode(_mac(mac_key, salt, nonce, ct)).decode("ascii"),
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(blob, indent=2), encoding="utf-8")
        return True

    # -- access (names only in repr/keys; values always SecretStr) --
    def set(self, name: str, value: Any):
        raw = _raw(value)
        if raw is None:
            return Err(FsError("ETYPE", f"secret value for {name!r} must be str or SecretStr"))
        self._data[name] = raw
        return Ok(self)

    def get(self, name: str):
        if name not in self._data:
            return Err(FsError("ENOENT", f"no secret named {name!r} in vault"))
        return Ok(SecretStr(self._data[name]))

    def verify(self, name: str, candidate: Any) -> bool:
        stored = self._data.get(name)
        raw = _raw(candidate)
        return stored is not None and raw is not None and hmac.compare_digest(stored, raw)

    def delete(self, name: str) -> bool:
        return self._data.pop(name, None) is not None

    def keys(self) -> list:
        return sorted(self._data)

    def __contains__(self, name: str) -> bool:
        return name in self._data

    def __repr__(self) -> str:
        return f"Vault(path={str(self._path)!r}, keys={self.keys()!r})"


def resolve(name: str, env_name: Optional[str] = None,
            vault: Optional[Vault] = None, env: Optional[Mapping] = None):
    """Env first (``env_name`` or ``name``), then vault, else ``Err``."""
    r = load_from_env(env_name or name, env)
    if r.is_ok():
        return r
    if vault is not None:
        return vault.get(name)
    return r
