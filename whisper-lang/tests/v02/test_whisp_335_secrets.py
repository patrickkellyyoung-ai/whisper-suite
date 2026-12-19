"""WHISP-335 acceptance: secrets redact in repr/str and the vault round-trips.

Run: python tests/v02/test_whisp_335_secrets.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.fs import Err, Ok  # noqa: E402
from whisper_lang.stdlib.secrets_lib import (  # noqa: E402
    EnvVault, SecretStr, Vault, generate, load_from_env, redact,
    redact_obj, resolve,
)

RAW = "sk-live-EXAMPLEKEY-1234567890"


def test_str_repr_format_all_redacted():
    s = SecretStr(RAW)
    assert str(s) == "***" and repr(s) == "SecretStr(***)"
    assert f"value={s}" == "value=***"
    assert "{}".format(s) == "***"
    assert RAW not in repr([s]) and RAW not in repr({"k": s})
    assert RAW not in str(s) and RAW not in f"{s!r}"


def test_reveal_eq_and_matches():
    s = SecretStr(RAW)
    assert s.reveal() == RAW and s.get_secret_value() == RAW
    assert s == RAW and s == SecretStr(RAW)
    assert s != "wrong"
    assert s.matches(RAW) and s.matches(SecretStr(RAW)) and not s.matches("nope")
    assert bool(s) and len(s) == len(RAW)
    assert not SecretStr("") and len(SecretStr("")) == 0


def test_env_loading():
    env = {"API_KEY": RAW, "EMPTY": ""}
    r = load_from_env("API_KEY", env)
    assert isinstance(r, Ok) and r.value.reveal() == RAW and str(r.value) == "***"
    missing = load_from_env("NOPE", env)
    assert isinstance(missing, Err) and missing.error.code == "ENOENT"
    assert isinstance(load_from_env("EMPTY", env), Err)
    vault = EnvVault(env)
    assert "API_KEY" in vault and "EMPTY" not in vault
    assert vault.keys() == ["API_KEY"]
    assert RAW not in repr(vault) and "API_KEY" in repr(vault)


def test_vault_roundtrip_and_no_plaintext_on_disk(tmp=None):
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "sub" / "vault.json"
        v = Vault.create(path, "correct horse battery staple")
        assert isinstance(v.set("openai", RAW), Ok)
        assert isinstance(v.set("db", SecretStr("postgres://u:p@h/db")), Ok)
        assert v.persist() is True
        on_disk = path.read_text(encoding="utf-8")
        assert RAW not in on_disk and "postgres" not in on_disk
        blob = json.loads(on_disk)
        assert blob["format"] == "whisp-vault-v1" and blob["kdf"] == "pbkdf2-hmac-sha256"
        assert set(blob) >= {"salt", "nonce", "ciphertext", "mac"}

        opened = Vault.open(path, "correct horse battery staple")
        assert isinstance(opened, Ok), opened
        vault = opened.value
        assert vault.keys() == ["db", "openai"]
        got = vault.get("openai")
        assert isinstance(got, Ok) and got.value.reveal() == RAW
        assert str(got.value) == "***" and RAW not in repr(vault)
        assert RAW not in repr(got.value)


def test_vault_wrong_passphrase_and_tamper():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "v.json"
        v = Vault.create(path, "right-pass")
        v.set("k", RAW)
        v.persist()
        wrong = Vault.open(path, "wrong-pass")
        assert isinstance(wrong, Err) and wrong.error.code == "EAUTH"
        # tamper with ciphertext
        blob = json.loads(path.read_text(encoding="utf-8"))
        blob["ciphertext"] = ("A" if blob["ciphertext"][0] != "A" else "B") + blob["ciphertext"][1:]
        path.write_text(json.dumps(blob), encoding="utf-8")
        tampered = Vault.open(path, "right-pass")
        assert isinstance(tampered, Err) and tampered.error.code == "EAUTH"
        missing = Vault.open(Path(td) / "nope.json", "x")
        assert isinstance(missing, Err) and missing.error.code == "ENOENT"


def test_vault_delete_verify_type_check():
    with tempfile.TemporaryDirectory() as td:
        v = Vault.create(Path(td) / "v.json", "pw")
        assert isinstance(v.set("bad", 123), Err)
        v.set("k", RAW)
        assert v.verify("k", RAW) and v.verify("k", SecretStr(RAW))
        assert not v.verify("k", "no") and not v.verify("missing", RAW)
        assert "k" in v and v.delete("k") is True and v.delete("k") is False
        assert isinstance(v.get("k"), Err)


def test_redact_scrubs_logs_and_structures():
    s = SecretStr(RAW)
    line = redact(f"calling api with key {RAW} ok", s, RAW)
    assert RAW not in line and "***" in line
    obj = {"a": [f"token={RAW}", {"nested": RAW}], "s": s, "n": 7}
    cleaned = redact_obj(obj, s)
    assert RAW not in json.dumps(cleaned, default=str)
    assert cleaned["n"] == 7 and cleaned["s"] == "***"
    assert redact(s, s) == "***"


def test_resolve_env_precedence_then_vault():
    env = {"MYKEY": "from-env"}
    with tempfile.TemporaryDirectory() as td:
        v = Vault.create(Path(td) / "v.json", "pw")
        v.set("MYKEY", "from-vault")
        assert resolve("MYKEY", vault=v, env=env).value.reveal() == "from-env"
        assert resolve("MYKEY", vault=v, env={}).value.reveal() == "from-vault"
        assert resolve("OTHER", env_name="MYKEY", env=env).value.reveal() == "from-env"
        assert isinstance(resolve("NOPE", vault=v, env={}), Err)


def test_generate_is_random_and_redacted():
    a, b = generate(), generate()
    assert isinstance(a, SecretStr) and a.reveal() != b.reveal()
    assert len(a.reveal()) >= 40 and str(a) == "***"


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-335 PASS: std.secrets ({len(tests)} tests) - repr/str redacted, "
          "env + encrypted vault round-trip")
    print("WHISP335_SECRETS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
