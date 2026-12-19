"""WHISP-680: Package & Security Gate QA.

One gate run over the Frenzy-3/4 package-ecosystem and security
components.  Every gate is checked with real behavior (temp
workspaces, real publish/install round-trips, real sandbox checks,
real vault crypto) - nothing is stubbed or merely imported:

1. workspaces   - monorepo load, topological build order, lockfile drift
2. registry     - publish -> search -> install, tamper rejection
3. embed        - WEMB1 bundle round-trip, traversal guard
4. sandbox      - deny-by-default, scoped grants, pen spot-checks
5. secrets      - redaction in repr/str, encrypted vault round-trip
6. audit        - whisper audit finds seeded violations, clean passes
7. py-deps      - whisper.toml [python-dependencies] add/list/remove
8. dedup        - CAS store verify catches a tampered object

Prints WHISP680_PKG_SEC_GATE_OK only when every gate passes.

Run: python tests/v10/test_whisp_680_pkg_sec_gate.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def gate_workspaces() -> str:
    from whisper_lang.pkg.workspaces import (
        load_workspace, verify_workspace_lock, write_workspace_lock,
    )
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        (base / "whisper.toml").write_text(
            '[workspace]\nmembers = ["crates/*"]\n', encoding="utf-8")

        def mkrepo(rel, name, deps=""):
            d = base / rel
            d.mkdir(parents=True, exist_ok=True)
            text = f'[package]\nname = "{name}"\nversion = "0.1.0"\nentry = "main.wh"\n'
            if deps:
                text += "\n[dependencies]\n" + deps
            (d / "whisper.toml").write_text(text, encoding="utf-8")

        mkrepo("crates/a", "alpha")
        mkrepo("crates/b", "beta", 'alpha = "^0.1.0"\n')
        ws = load_workspace(base)
        assert [m.name for m in ws.build_order()] == ["alpha", "beta"]
        lock = base / "ws.lock.json"
        write_workspace_lock(ws, lock)
        assert verify_workspace_lock(ws, lock) == []
    return "workspace build order + lock verify clean"


def gate_registry() -> str:
    from whisper_lang.pkg.registry_client import LocalRegistryClient
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        pkg = root / "src" / "pkglib"
        (pkg / "src").mkdir(parents=True)
        (pkg / "src" / "lib.wh").write_text("fn f() -> i64 { return 1 }\n",
                                            encoding="utf-8")
        reg = LocalRegistryClient(root / "registry")
        manifest = reg.publish(pkg, name="pkglib", version="1.0.0",
                               description="gate lib")
        assert manifest.sha256
        hits = reg.search("pkglib")
        assert len(hits) == 1 and hits[0].sha256 == manifest.sha256
        dest = reg.install("pkglib", root / "deps")
        assert (dest / "src" / "lib.wh").is_file()
        # tamper -> install must refuse
        archive = reg.archives_dir / manifest.archive_name
        blob = bytearray(archive.read_bytes())
        blob[len(blob) // 2] ^= 0xFF
        archive.write_bytes(bytes(blob))
        try:
            reg.install("pkglib", root / "deps2")
        except ValueError:
            pass
        else:
            raise AssertionError("tampered archive was installed")
    return "publish/search/install + tamper rejection"


def gate_embed() -> str:
    from whisper_lang.codegen.embed_assets import (
        AssetBundle, EmbedError, EmbeddedAssets,
    )
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "app.assets"
        b = AssetBundle()
        b.add_bytes("assets/data.bin", b"\x00\x01\x02" * 100)
        b.add_text("assets/readme.txt", "embedded")
        b.write(path)
        assets = EmbeddedAssets.open(path)
        assert assets.get("assets/data.bin") == b"\x00\x01\x02" * 100
        assert assets.get_text("assets/readme.txt") == "embedded"
        out = Path(td) / "out"
        assets.extract_all(out)
        assert (out / "assets" / "readme.txt").read_text(encoding="utf-8") == "embedded"
        try:
            AssetBundle().add_bytes("../escape.txt", b"x")
        except EmbedError:
            pass
        else:
            raise AssertionError("traversal arcname accepted")
    return "WEMB1 round-trip + traversal rejection"


def gate_sandbox() -> str:
    from whisper_lang.runtime.capability_sandbox import (
        PermissionDenied, Sandbox, SandboxedRuntime,
    )
    s = Sandbox()
    for label, fn in (
        ("fs.read", lambda: s.check_fs_read("/etc/passwd")),
        ("net", lambda: s.check_net("evil.example", 443)),
        ("run", lambda: s.check_run(["rm", "-rf", "/"])),
        ("env", lambda: s.check_env("AWS_SECRET")),
    ):
        try:
            fn()
        except PermissionDenied:
            pass
        else:
            raise AssertionError(f"default-deny failed for {label}")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "ok.txt").write_text("yes", encoding="utf-8")
        scoped = Sandbox.from_flags([f"--allow-read={root}"])
        rt = SandboxedRuntime(scoped)
        assert rt.read_text(root / "ok.txt") == "yes"
        try:
            rt.read_text(root / ".." / "outside.txt")
        except PermissionDenied:
            pass
        else:
            raise AssertionError("traversal escape succeeded")
    return "deny-by-default + scoped read + traversal blocked"


def gate_secrets() -> str:
    from whisper_lang.stdlib.fs import Ok
    from whisper_lang.stdlib.secrets_lib import SecretStr, Vault
    raw = "sk-live-GATEKEY-abcdef"
    s = SecretStr(raw)
    assert str(s) == "***" and repr(s) == "SecretStr(***)"
    assert raw not in repr([s]) and raw not in f"{s}"
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "vault.json"
        v = Vault.create(path, "gate-passphrase")
        v.set("api_key", raw)
        v.persist()
        assert raw.encode() not in path.read_bytes()
        opened = Vault.open(path, "gate-passphrase")
        assert isinstance(opened, Ok) and opened.value.get("api_key").value.reveal() == raw
        wrong = Vault.open(path, "nope")
        assert not wrong.is_ok()
    return "redaction + vault round-trip + wrong-passphrase rejection"


def gate_audit() -> str:
    from whisper_lang.tools.ai_audit import scan_source
    dirty = (
        'pyimport "os"\n'
        'fn main() -> int:\n'
        '    let password = "hunter2secret"\n'
        '    return eval(user_input)\n'
    )
    findings = scan_source(dirty, filename="dirty.wh")
    rules = {f.rule for f in findings}
    assert {"hardcoded-secret", "eval-exec", "powerful-pyimport"} <= rules, rules
    clean = scan_source("fn f() -> int:\n    return 1\n", filename="clean.wh")
    assert clean == [], clean
    return "seeded violations found, clean file passes"


def gate_py_deps() -> str:
    from whisper_lang.pkg.py_deps import (
        add_python_dependency, list_python_dependencies,
        remove_python_dependency,
    )
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "whisper.toml").write_text(
            '[package]\nname = "demo"\nversion = "0.1.0"\nentry = "main.wh"\n',
            encoding="utf-8")
        add_python_dependency(root, "requests[security]>=2.28,<3")
        add_python_dependency(root, "numpy")
        names = {r.name: str(r) for r in list_python_dependencies(root)}
        assert names["requests"] == "requests[security]>=2.28,<3"
        assert names["numpy"] == "numpy"
        remove_python_dependency(root, "numpy")
        assert [r.name for r in list_python_dependencies(root)] == ["requests"]
        text = (root / "whisper.toml").read_text(encoding="utf-8")
        assert '[package]\nname = "demo"' in text  # manifest otherwise preserved
    return "py-add/py-remove round-trip, manifest preserved"


def gate_dedup() -> str:
    from whisper_lang.stdlib.dedup_lib import DedupStore
    with tempfile.TemporaryDirectory() as td:
        store = DedupStore(Path(td) / "cas")
        digest = store.put_bytes(b"gate payload" * 100)
        assert store.verify() == []
        obj = store.object_path(digest)
        obj.write_bytes(b"tampered!")
        assert store.verify() == [digest]
    return "CAS verify catches tampering"


GATES = [
    ("workspaces", gate_workspaces),
    ("registry", gate_registry),
    ("embed-assets", gate_embed),
    ("capability-sandbox", gate_sandbox),
    ("secrets", gate_secrets),
    ("whisper-audit", gate_audit),
    ("py-deps", gate_py_deps),
    ("dedup-store", gate_dedup),
]


def main() -> int:
    assert len(GATES) == 8
    failures = 0
    for name, fn in GATES:
        try:
            detail = fn()
            print(f"  [PASS] {name:<20} {detail}")
        except Exception as exc:  # noqa: BLE001 - gate reports any failure mode
            failures += 1
            print(f"  [FAIL] {name:<20} {type(exc).__name__}: {exc}")
    print(f"gates: {len(GATES) - failures}/{len(GATES)} passed")
    if failures:
        print(f"WHISP-680 FAIL: {failures} package/security gate(s) red")
        return 1
    print("WHISP-680 PASS: Package & Security Gate - all 8 gates green")
    print("WHISP680_PKG_SEC_GATE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
