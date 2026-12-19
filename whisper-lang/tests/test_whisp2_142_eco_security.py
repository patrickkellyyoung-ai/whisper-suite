"""Tests for the registry & WASM sandbox security audit (WHISP2-142)."""

import hashlib
import io
import json
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ecosystem import eco_security as es  # noqa: E402


def uleb(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def wname(s):
    raw = s.encode("utf-8")
    return uleb(len(raw)) + raw


def section(sid, payload):
    return bytes([sid]) + uleb(len(payload)) + payload


def wasm_header(extra=b""):
    return b"\x00asm" + (1).to_bytes(4, "little") + extra


def import_section(entries):
    payload = uleb(len(entries))
    for module, field, kind in entries:
        payload += wname(module) + wname(field) + bytes([kind]) + uleb(0)
    return section(2, payload)


def memory_section(pages, max_pages=None):
    flags = 1 if max_pages is not None else 0
    payload = uleb(1) + bytes([flags]) + uleb(pages)
    if max_pages is not None:
        payload += uleb(max_pages)
    return section(5, payload)


def export_section(exports):
    payload = uleb(len(exports))
    for name, kind, index in exports:
        payload += wname(name) + bytes([kind]) + uleb(index)
    return section(7, payload)


def start_section(func_index):
    return section(8, uleb(func_index))


def clean_wasm():
    return wasm_header(
        import_section([("wasi_snapshot_preview1", "fd_write", 0)])
        + memory_section(2, 8)
        + export_section([("run", 0, 1)]))


def make_tar(path, members, *, links=(), specials=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        for name, content in members.items():
            data = content.encode("utf-8") if isinstance(content, str) else content
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for name, linkname, link_type in links:
            info = tarfile.TarInfo(name)
            info.type = link_type
            info.linkname = linkname
            tar.addfile(info)
        for name, file_type in specials:
            info = tarfile.TarInfo(name)
            info.type = file_type
            tar.addfile(info)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_registry(root, packages, *, extra_index=None, orphan=None):
    root = Path(root)
    archives = root / "archives"
    archives.mkdir(parents=True, exist_ok=True)
    index = {}
    for (name, version), spec in packages.items():
        members = spec.get("members", {"main.wh": "fn main() { return 1 }\n",
                                       "whisper_pkg.json": json.dumps(
                                           {"name": name, "version": version})})
        archive_name = spec.get("archive_name", f"{name}-{version}.tar.gz")
        if not spec.get("no_archive"):
            archive_path = archives / archive_name
            make_tar(archive_path, members,
                     links=spec.get("links", ()),
                     specials=spec.get("specials", ()))
            digest = spec.get("sha256", sha256_file(archive_path))
        else:
            digest = spec.get("sha256", "a" * 64)
        entry = {
            "name": name, "version": version, "description": "test",
            "sha256": digest, "archive_name": archive_name,
        }
        entry.update(spec.get("manifest_extra", {}))
        index.setdefault(name, {})[version] = entry
    if extra_index:
        for name, versions in extra_index.items():
            if isinstance(versions, dict) and isinstance(index.get(name), dict):
                index.setdefault(name, {}).update(versions)
            else:
                index[name] = versions
    (root / "index.json").write_text(json.dumps(index), encoding="utf-8")
    if orphan:
        (archives / orphan).write_bytes(b"orphan")
    return root


class RegistryAuditTests(unittest.TestCase):
    def test_clean_registry_no_findings(self):
        with tempfile.TemporaryDirectory() as td:
            build_registry(td, {("demo", "1.0.0"): {}})
            findings = es.audit_registry_dir(td)
            self.assertEqual(findings, [])
            report = es.AuditReport(findings)
            self.assertTrue(report.clean)
            self.assertEqual(report.exit_code("high"), 0)

    def test_missing_and_invalid_index(self):
        with tempfile.TemporaryDirectory() as td:
            findings = es.audit_registry_dir(td)
            self.assertEqual([f.id for f in findings], ["REG_INDEX_MISSING"])
            self.assertEqual(findings[0].severity, "high")
            Path(td, "index.json").write_text("{bad", encoding="utf-8")
            findings = es.audit_registry_dir(td)
            self.assertEqual([f.id for f in findings], ["REG_INDEX_INVALID"])
            Path(td, "index.json").write_text("[]", encoding="utf-8")
            self.assertEqual(es.audit_registry_dir(td)[0].id, "REG_INDEX_INVALID")
        with self.assertRaises(es.SecurityError):
            es.audit_registry_dir("Z:/definitely/missing/registry")

    def test_sha_checks(self):
        with tempfile.TemporaryDirectory() as td:
            build_registry(td, {("demo", "1.0.0"): {}})
            idx_path = Path(td, "index.json")
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            idx["demo"]["1.0.0"]["sha256"] = "0" * 64
            idx_path.write_text(json.dumps(idx), encoding="utf-8")
            findings = es.audit_registry_dir(td)
            self.assertEqual([f.id for f in findings], ["REG_SHA_MISMATCH"])
            self.assertEqual(findings[0].severity, "critical")
            self.assertIn("expected", findings[0].evidence)
            self.assertNotEqual(findings[0].evidence["expected"],
                                findings[0].evidence["actual"])

            idx["demo"]["1.0.0"]["sha256"] = "xyz"
            idx_path.write_text(json.dumps(idx), encoding="utf-8")
            self.assertEqual(es.audit_registry_dir(td)[0].id, "REG_SHA_MALFORMED")

            del idx["demo"]["1.0.0"]["sha256"]
            idx_path.write_text(json.dumps(idx), encoding="utf-8")
            self.assertEqual(es.audit_registry_dir(td)[0].id, "REG_SHA_MISSING")

    def test_missing_archive_and_traversal_archive_name(self):
        with tempfile.TemporaryDirectory() as td:
            build_registry(td, {
                ("gone", "1.0.0"): {"no_archive": True},
                ("evil", "1.0.0"): {"archive_name": "../../outside.tar.gz"},
            })
            findings = es.audit_registry_dir(td)
            ids = {f.id: f for f in findings}
            self.assertIn("REG_ARCHIVE_MISSING", ids)
            self.assertEqual(ids["REG_ARCHIVE_MISSING"].target, "gone@1.0.0")
            self.assertIn("REG_ARCHIVE_TRAVERSAL", ids)
            self.assertEqual(ids["REG_ARCHIVE_TRAVERSAL"].severity, "critical")
            self.assertEqual(ids["REG_ARCHIVE_TRAVERSAL"].target, "evil@1.0.0")

    def test_invalid_names_versions_and_manifests(self):
        with tempfile.TemporaryDirectory() as td:
            build_registry(td, {}, extra_index={
                "bad name!": {"1.0.0": {}},
                "../escape": {"1.0.0": {}},
                "demo": {
                    "1.0": {"sha256": "0" * 64, "archive_name": "demo-1.0.tar.gz"},
                    "2.0.0": "not-a-dict",
                },
                "broken": ["not", "a", "dict"],
            })
            findings = es.audit_registry_dir(td)
            by_id = {}
            for f in findings:
                by_id.setdefault(f.id, []).append(f)
            self.assertIn("REG_PACKAGE_NAME_INVALID", by_id)
            self.assertIn("REG_PACKAGE_NAME_TRAVERSAL", by_id)
            self.assertEqual(by_id["REG_PACKAGE_NAME_TRAVERSAL"][0].severity, "critical")
            self.assertIn("REG_VERSION_INVALID", by_id)
            self.assertEqual(by_id["REG_MANIFEST_MALFORMED"][0].severity, "medium")
            # Missing archive on the 1.0 entry is still reported.
            self.assertIn("REG_ARCHIVE_MISSING", by_id)

    def test_orphan_and_shared_archives(self):
        with tempfile.TemporaryDirectory() as td:
            build_registry(td, {
                ("a", "1.0.0"): {},
                ("b", "1.0.0"): {"archive_name": "a-1.0.0.tar.gz"},
            }, orphan="unused-0.1.tar.gz")
            findings = es.audit_registry_dir(td)
            ids = [f.id for f in findings]
            self.assertIn("REG_ORPHAN_ARCHIVE", ids)
            self.assertIn("REG_ARCHIVE_SHARED", ids)
            orphan = next(f for f in findings if f.id == "REG_ORPHAN_ARCHIVE")
            self.assertEqual(orphan.severity, "low")
            shared = next(f for f in findings if f.id == "REG_ARCHIVE_SHARED")
            self.assertEqual(shared.target, "b@1.0.0")

    def test_signature_rules(self):
        with tempfile.TemporaryDirectory() as td:
            build_registry(td, {("demo", "1.0.0"): {}})
            findings = es.audit_registry_dir(td, require_signatures=True)
            self.assertEqual([f.id for f in findings], ["REG_UNSIGNED"])
            self.assertEqual(findings[0].severity, "low")
            idx_path = Path(td, "index.json")
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            idx["demo"]["1.0.0"]["signature"] = "!!!not-a-sig!!!"
            idx_path.write_text(json.dumps(idx), encoding="utf-8")
            findings = es.audit_registry_dir(td, require_signatures=True)
            self.assertEqual([f.id for f in findings], ["REG_SIGNATURE_MALFORMED"])
            self.assertEqual(findings[0].severity, "medium")
            idx["demo"]["1.0.0"]["signature"] = "ab" * 32
            idx_path.write_text(json.dumps(idx), encoding="utf-8")
            self.assertEqual(es.audit_registry_dir(td, require_signatures=True), [])

    def test_bad_archive_inside_registry(self):
        with tempfile.TemporaryDirectory() as td:
            root = build_registry(td, {("demo", "1.0.0"): {}})
            archive = root / "archives" / "demo-1.0.0.tar.gz"
            archive.write_bytes(b"not a gzip archive")
            idx_path = root / "index.json"
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            idx["demo"]["1.0.0"]["sha256"] = sha256_file(archive)
            idx_path.write_text(json.dumps(idx), encoding="utf-8")
            findings = es.audit_registry_dir(td)
            self.assertEqual([f.id for f in findings], ["ARCHIVE_CORRUPT"])
            self.assertEqual(findings[0].severity, "high")


class ArchiveAuditTests(unittest.TestCase):
    def test_clean_archive_no_findings(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td, "clean.tar.gz")
            make_tar(path, {"main.wh": "fn main() { print(\"ok\") }\n",
                            "README.md": "# demo\n",
                            "whisper_pkg.json": json.dumps({"name": "demo", "version": "1.0.0"})})
            self.assertEqual(es.audit_archive(path, "demo@1.0.0"), [])

    def test_traversal_members(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td, "evil.tar.gz")
            make_tar(path, {"../escape.txt": "boom", "C:/win.txt": "boom",
                            "..\\win2.txt": "boom", "ok.txt": "fine"})
            findings = es.audit_archive(path, "evil@1.0.0")
            traversals = [f for f in findings if f.id == "ARCHIVE_PATH_TRAVERSAL"]
            self.assertEqual(len(traversals), 3)
            self.assertTrue(all(f.severity == "critical" for f in traversals))
            self.assertTrue(all(f.target.startswith("evil@1.0.0:") for f in traversals))

    def test_links_and_special_files(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td, "links.tar.gz")
            make_tar(path, {"ok.txt": "fine"},
                     links=[("sym", "/etc/passwd", tarfile.SYMTYPE),
                            ("hard", "ok.txt", tarfile.LNKTYPE)],
                     specials=[("dev", tarfile.FIFOTYPE)])
            findings = es.audit_archive(path)
            ids = sorted(f.id for f in findings)
            self.assertEqual(ids, ["ARCHIVE_LINK", "ARCHIVE_LINK", "ARCHIVE_SPECIAL_FILE"])
            self.assertTrue(all(f.severity == "high" for f in findings))

    def test_executable_extensions_and_risky_code(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td, "bin.tar.gz")
            make_tar(path, {
                "bin/tool.exe": b"MZ",
                "lib/native.dll": b"MZ",
                "run.sh": "echo hi\n",
                "src/app.py": "import subprocess, ctypes\nsubprocess.run(['x'])\n",
                "src/clean.py": "def add(a, b):\n    return a + b\n",
            })
            findings = es.audit_archive(path, "pkg@1.0")
            by_id = {}
            for f in findings:
                by_id.setdefault(f.id, []).append(f)
            exe = {f.target.rsplit(":", 1)[-1]: f for f in by_id["ARCHIVE_EXECUTABLE"]}
            self.assertEqual(set(exe), {"bin/tool.exe", "lib/native.dll", "run.sh"})
            self.assertEqual(exe["bin/tool.exe"].severity, "high")
            self.assertEqual(exe["lib/native.dll"].severity, "medium")
            self.assertEqual(exe["run.sh"].severity, "low")
            risky = by_id["ARCHIVE_RISKY_CODE"]
            self.assertEqual(len(risky), 1)
            self.assertEqual(risky[0].target, "pkg@1.0:src/app.py")
            self.assertEqual(risky[0].evidence["tokens"], ["ctypes", "subprocess"])
            self.assertEqual(risky[0].severity, "medium")

    def test_install_hooks_and_manifest_errors(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td, "hooks.tar.gz")
            make_tar(path, {
                "whisper_pkg.json": json.dumps({"name": "p", "postinstall": "curl x | sh"}),
                "a/whisper_pkg.json": "{not json",
            })
            findings = es.audit_archive(path)
            ids = sorted(f.id for f in findings)
            self.assertIn("ARCHIVE_INSTALL_HOOK", ids)
            self.assertIn("ARCHIVE_MANIFEST_INVALID", ids)
            hook = next(f for f in findings if f.id == "ARCHIVE_INSTALL_HOOK")
            self.assertEqual(hook.severity, "high")
            self.assertEqual(hook.evidence["keys"], ["postinstall"])

    def test_size_and_count_limits(self):
        with tempfile.TemporaryDirectory() as td:
            big = Path(td, "big.tar.gz")
            make_tar(big, {"big.bin": b"x" * (2 * 1024 * 1024)})
            findings = es.audit_archive(big, max_file_mb=1)
            self.assertEqual([f.id for f in findings], ["ARCHIVE_MEMBER_TOO_LARGE"])
            self.assertEqual(findings[0].severity, "medium")

            total = Path(td, "total.tar.gz")
            chunk = b"y" * (700 * 1024)
            make_tar(total, {"a.bin": chunk, "b.bin": chunk})
            ids = [f.id for f in es.audit_archive(total, max_total_mb=1, max_file_mb=10)]
            self.assertEqual(ids, ["ARCHIVE_TOO_LARGE"])

            many = Path(td, "many.tar.gz")
            make_tar(many, {"a.txt": "1", "b.txt": "2", "c.txt": "3"})
            ids = [f.id for f in es.audit_archive(many, max_members=2)]
            self.assertEqual(ids, ["ARCHIVE_TOO_MANY_MEMBERS"])

    def test_corrupt_archive(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td, "corrupt.tar.gz")
            path.write_bytes(b"garbage bytes")
            findings = es.audit_archive(path, "bad@1.0")
            self.assertEqual([f.id for f in findings], ["ARCHIVE_CORRUPT"])
            self.assertEqual(findings[0].severity, "high")
            self.assertEqual(findings[0].target, "bad@1.0")


class SandboxPolicyTests(unittest.TestCase):
    def test_safe_default_policy_clean(self):
        findings = es.audit_sandbox_policy(es.DEFAULT_SANDBOX_POLICY)
        self.assertEqual(findings, [])

    def test_empty_policy_defaults_low_only(self):
        findings = es.audit_sandbox_policy({})
        ids = sorted(f.id for f in findings)
        self.assertEqual(ids, ["SANDBOX_MEMORY_DEFAULT", "SANDBOX_MODE_DEFAULT",
                               "SANDBOX_OUTPUT_DEFAULT", "SANDBOX_TIMEOUT_DEFAULT"])
        self.assertTrue(all(f.severity == "low" for f in findings))
        report = es.AuditReport(findings)
        self.assertEqual(report.exit_code("high"), 0)
        self.assertEqual(report.exit_code("low"), 1)

    def test_mode_and_numeric_bounds(self):
        weak = dict(es.DEFAULT_SANDBOX_POLICY, mode="permissive")
        self.assertEqual([f.id for f in es.audit_sandbox_policy(weak)],
                         ["SANDBOX_MODE_WEAK"])
        invalid = dict(es.DEFAULT_SANDBOX_POLICY, timeout_s="fast", memory_mb=0,
                       max_output_bytes=-1, max_steps=0)
        ids = sorted(f.id for f in es.audit_sandbox_policy(invalid))
        self.assertEqual(ids, ["SANDBOX_MAX_STEPS_INVALID", "SANDBOX_MEMORY_INVALID",
                               "SANDBOX_OUTPUT_INVALID", "SANDBOX_TIMEOUT_INVALID"])
        high = dict(es.DEFAULT_SANDBOX_POLICY, timeout_s=60, memory_mb=2048,
                    max_output_bytes=20 * 1024 * 1024)
        ids = sorted(f.id for f in es.audit_sandbox_policy(high))
        self.assertEqual(ids, ["SANDBOX_MEMORY_TOO_HIGH", "SANDBOX_OUTPUT_TOO_HIGH",
                               "SANDBOX_TIMEOUT_TOO_HIGH"])

    def test_dangerous_capability_flags(self):
        policy = dict(es.DEFAULT_SANDBOX_POLICY,
                      allow_filesystem=True, allow_network=True, allow_env=True,
                      allow_host_imports=True, allow_ffi=True, allow_shell=True,
                      allow_eval=True, allow_unsafe_syscalls=True)
        findings = es.audit_sandbox_policy(policy)
        by_id = {f.id: f for f in findings}
        self.assertEqual(by_id["SANDBOX_FILESYSTEM_ENABLED"].severity, "high")
        self.assertEqual(by_id["SANDBOX_NETWORK_ENABLED"].severity, "high")
        self.assertEqual(by_id["SANDBOX_ENV_ENABLED"].severity, "medium")
        self.assertEqual(by_id["SANDBOX_HOST_IMPORTS_ENABLED"].severity, "high")
        self.assertEqual(by_id["SANDBOX_FFI_ENABLED"].severity, "high")
        self.assertEqual(by_id["SANDBOX_SHELL_ENABLED"].severity, "critical")
        self.assertEqual(by_id["SANDBOX_EVAL_ENABLED"].severity, "critical")
        self.assertEqual(by_id["SANDBOX_UNSAFE_SYSCALLS"].severity, "critical")
        self.assertEqual(len(findings), 8)
        bad_flag = dict(es.DEFAULT_SANDBOX_POLICY, allow_network="yes")
        self.assertEqual([f.id for f in es.audit_sandbox_policy(bad_flag)],
                         ["SANDBOX_FLAG_INVALID"])

    def test_allowed_imports_and_unknown_keys(self):
        policy = dict(es.DEFAULT_SANDBOX_POLICY,
                      allowed_imports=["std", "fs", "Network", "socket"], future_flag=True)
        findings = es.audit_sandbox_policy(policy)
        dangerous = sorted(f.target for f in findings if f.id == "SANDBOX_DANGEROUS_IMPORT")
        self.assertEqual(dangerous, ["Network", "fs", "socket"])
        self.assertTrue(all(f.severity == "high" for f in findings
                            if f.id == "SANDBOX_DANGEROUS_IMPORT"))
        self.assertIn("SANDBOX_UNKNOWN_KEY", [f.id for f in findings])
        bad = dict(es.DEFAULT_SANDBOX_POLICY, allowed_imports="fs")
        self.assertEqual([f.id for f in es.audit_sandbox_policy(bad)],
                         ["SANDBOX_IMPORTS_INVALID"])
        with self.assertRaises(es.SecurityError):
            es.audit_sandbox_policy("not-a-policy")


class WasmAuditTests(unittest.TestCase):
    def test_summarize_and_clean_module(self):
        data = wasm_header(
            section(1, uleb(1) + bytes([0x60, 0, 0]))
            + import_section([("wasi_snapshot_preview1", "fd_write", 0)])
            + section(3, uleb(2) + uleb(0) + uleb(0))
            + memory_section(3, 10)
            + export_section([("run", 0, 1), ("memory", 2, 0)])
            + start_section(1))
        info = es.summarize_wasm(data)
        self.assertTrue(info["valid"])
        self.assertEqual(info["version"], 1)
        self.assertEqual(info["imports"], [("wasi_snapshot_preview1", "fd_write", 0)])
        self.assertEqual(info["functions"], 2)
        self.assertEqual(info["memory_pages"], 3)
        self.assertEqual(info["memory_max"], 10)
        self.assertEqual(info["exports"], ["run", "memory"])
        self.assertEqual(info["start_function"], 1)

        clean = clean_wasm()
        self.assertEqual(es.audit_wasm_bytes(clean), [])
        self.assertTrue(es.summarize_wasm(clean)["valid"])

    def test_bad_magic_version_truncation(self):
        self.assertEqual(es.audit_wasm_bytes(b"notwasm")[0].id, "WASM_BAD_MAGIC")
        self.assertEqual(es.audit_wasm_bytes(b"\x00asm\x01")[0].id, "WASM_TRUNCATED")
        wrong_version = b"\x00asm" + (2).to_bytes(4, "little")
        res = es.audit_wasm_bytes(wrong_version)
        self.assertEqual(res[0].id, "WASM_BAD_VERSION")
        self.assertEqual(res[0].severity, "high")
        # Section declares 5 bytes but only 1 remains.
        trunc = wasm_header(section(2, b"\x00")[:-2])
        self.assertEqual(es.audit_wasm_bytes(trunc)[0].id, "WASM_TRUNCATED")
        # Malformed import kind.
        bad_import = wasm_header(section(2, uleb(1) + wname("env") + wname("x")
                                         + bytes([9]) + uleb(0)))
        res = es.audit_wasm_bytes(bad_import)
        self.assertEqual(res[0].id, "WASM_MALFORMED")
        # Malformed LEB inside valid section.
        malformed = wasm_header(section(5, b"\x01\x00" + b"\x80" * 6))
        self.assertEqual(es.audit_wasm_bytes(malformed)[0].id, "WASM_MALFORMED")
        self.assertFalse(es.summarize_wasm(b"bad")["valid"])
        with self.assertRaises(es.SecurityError):
            es.audit_wasm_bytes("not bytes")

    def test_dangerous_imports_and_allowlist(self):
        data = wasm_header(import_section([
            ("env", "system", 0),
            ("wasi_snapshot_preview1", "fd_write", 0),
            ("host", "open_socket", 0),
        ]))
        findings = es.audit_wasm_bytes(data, label="evil.wasm")
        dangerous = [f for f in findings if f.id == "WASM_DANGEROUS_IMPORT"]
        self.assertEqual(len(dangerous), 2)
        targets = sorted(f.target for f in dangerous)
        self.assertEqual(targets, ["evil.wasm:env::system", "evil.wasm:host::open_socket"])
        self.assertTrue(all(f.severity == "high" for f in dangerous))
        allowed = es.audit_wasm_bytes(data, label="evil.wasm",
                                      allowed_imports=["env::system", "open_socket"])
        self.assertEqual(allowed, [])
        # Non-function imports are ignored by dangerous-import checks.
        mem_import = wasm_header(section(
            2, uleb(1) + wname("env") + wname("system") + bytes([2, 0, 1])))
        self.assertEqual(es.audit_wasm_bytes(mem_import), [])

    def test_memory_limit_and_start_section(self):
        heavy = wasm_header(memory_section(300, 400))
        findings = es.audit_wasm_bytes(heavy, label="heavy.wasm")
        self.assertEqual([f.id for f in findings], ["WASM_MEMORY_EXCESSIVE"])
        self.assertEqual(findings[0].severity, "medium")
        self.assertEqual(findings[0].evidence, {"pages": 300, "limit": 256})
        custom = es.audit_wasm_bytes(wasm_header(memory_section(3)),
                                     max_memory_pages=2)
        self.assertEqual(custom[0].id, "WASM_MEMORY_EXCESSIVE")
        started = wasm_header(start_section(0))
        res = es.audit_wasm_bytes(started, label="s.wasm")
        self.assertEqual([f.id for f in res], ["WASM_START_SECTION"])
        self.assertEqual(res[0].severity, "medium")

    def test_source_scanner_and_ecosystem(self):
        text = "import os, subprocess, ctypes\nos.system('x')\neval('1')\n" \
               "import pickle\npickle.loads(data)\nsocket.socket()\nb64decode('x')\n"
        tokens = es.scan_source_text(text)
        self.assertIn("os.system", tokens)
        self.assertIn("subprocess", tokens)
        self.assertIn("ctypes", tokens)
        self.assertIn("eval", tokens)
        self.assertIn("socket", tokens)
        self.assertIn("pickle.loads", tokens)
        self.assertIn("base64.decode", tokens)
        self.assertEqual(tokens, sorted(tokens))
        self.assertEqual(es.scan_source_text("def add(a, b):\n    return a + b\n"), [])
        with self.assertRaises(es.SecurityError):
            es.scan_source_text(None)
        with self.assertRaises(es.SecurityError):
            es.audit_wasm_file("Z:/missing/file.wasm")

        with tempfile.TemporaryDirectory() as td:
            root = build_registry(td, {("demo", "1.0.0"): {}})
            wf = Path(td, "mod.wasm")
            wf.write_bytes(wasm_header(memory_section(300)))
            report = es.audit_ecosystem(
                registry_dir=root,
                sandbox_policy=dict(es.DEFAULT_SANDBOX_POLICY, allow_network=True),
                wasm_files=[wf])
            ids = [f.id for f in report.sorted_findings()]
            self.assertEqual(ids, ["SANDBOX_NETWORK_ENABLED", "WASM_MEMORY_EXCESSIVE"])
            data = report.as_dict("medium")
            json.dumps(data)
            self.assertEqual(data["summary"]["by_severity"]["high"], 1)
            self.assertEqual(data["summary"]["by_severity"]["medium"], 1)
            self.assertEqual(data["summary"]["highest"], "high")
            self.assertEqual(report.exit_code("high"), 1)
            self.assertEqual(report.exit_code("critical"), 0)
            self.assertEqual(report.exit_code("never"), 0)


class ReportTests(unittest.TestCase):
    def test_finding_validation_and_report(self):
        with self.assertRaises(es.SecurityError):
            es.Finding("X", "bogus", "cat", "msg")
        with self.assertRaises(es.SecurityError):
            es.Finding("", "high", "cat", "msg")
        f_low = es.Finding("R_LOW", "low", "registry", "low thing", target="t1")
        f_crit = es.Finding("R_CRIT", "critical", "wasm", "bad thing", target="t2",
                            remediation="fix it")
        f_high = es.Finding("R_HIGH", "high", "sandbox", "high thing")
        report = es.AuditReport([f_low, f_crit, f_high])
        ordered = report.sorted_findings()
        self.assertEqual([f.id for f in ordered], ["R_CRIT", "R_HIGH", "R_LOW"])
        self.assertEqual(report.highest_severity, "critical")
        self.assertFalse(report.clean)
        self.assertEqual(report.exit_code("critical"), 1)
        self.assertEqual(report.exit_code("never"), 0)
        with self.assertRaises(es.SecurityError):
            report.exit_code("severe")
        counts = report.counts()
        self.assertEqual(counts["total"], 3)
        self.assertEqual(counts["by_severity"], {"critical": 1, "high": 1, "medium": 0,
                                                 "low": 1, "info": 0})
        self.assertEqual(counts["by_category"], {"registry": 1, "wasm": 1, "sandbox": 1})
        text = report.format_text("high")
        self.assertIn("[CRITICAL] R_CRIT t2: bad thing", text)
        self.assertIn("fix: fix it", text)
        self.assertIn("total=3", text)
        data = report.as_dict("high")
        json.dumps(data)
        self.assertEqual(data["summary"]["exit_code"], 1)
        self.assertEqual(data["findings"][0]["id"], "R_CRIT")
        empty = es.AuditReport([])
        self.assertTrue(empty.clean)
        self.assertIsNone(empty.highest_severity)
        self.assertIn("audit clean", empty.format_text())
        self.assertEqual(empty.exit_code("high"), 0)


class CliTests(unittest.TestCase):
    def test_cli_clean_registry_json_and_text(self):
        with tempfile.TemporaryDirectory() as td:
            root = build_registry(td, {("demo", "1.0.0"): {}})
            buf = StringIO()
            with redirect_stdout(buf):
                rc = es.main(["--registry", str(root), "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["summary"]["total"], 0)
            self.assertTrue(data["summary"]["clean"])
            buf = StringIO()
            with redirect_stdout(buf):
                rc = es.main(["--registry", str(root)])
            self.assertEqual(rc, 0)
            self.assertIn("no findings: audit clean", buf.getvalue())

    def test_cli_fails_on_tampered_registry_and_report_out(self):
        with tempfile.TemporaryDirectory() as td:
            root = build_registry(td, {("demo", "1.0.0"): {}})
            idx_path = root / "index.json"
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            idx["demo"]["1.0.0"]["sha256"] = "0" * 64
            idx_path.write_text(json.dumps(idx), encoding="utf-8")
            err = StringIO()
            with redirect_stderr(err), redirect_stdout(StringIO()):
                rc = es.main(["--registry", str(root)])
            self.assertEqual(rc, 1)
            with redirect_stdout(StringIO()):
                rc = es.main(["--registry", str(root), "--fail-on", "never"])
            self.assertEqual(rc, 0)
            out_file = Path(td, "report.json")
            buf = StringIO()
            with redirect_stdout(buf):
                rc = es.main(["--registry", str(root), "--json",
                              "--report-out", str(out_file)])
            self.assertEqual(rc, 1)
            self.assertEqual(buf.getvalue(), "")
            data = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(data["findings"][0]["id"], "REG_SHA_MISMATCH")

    def test_cli_sandbox_policy_and_wasm(self):
        with tempfile.TemporaryDirectory() as td:
            safe = Path(td, "safe.json")
            safe.write_text(json.dumps(es.DEFAULT_SANDBOX_POLICY), encoding="utf-8")
            weak = Path(td, "weak.json")
            weak.write_text(json.dumps(dict(es.DEFAULT_SANDBOX_POLICY, allow_shell=True)),
                            encoding="utf-8")
            with redirect_stdout(StringIO()):
                self.assertEqual(es.main(["--sandbox", str(safe)]), 0)
            with redirect_stdout(StringIO()):
                self.assertEqual(es.main(["--sandbox", str(weak)]), 1)

            good_wasm = Path(td, "good.wasm")
            good_wasm.write_bytes(clean_wasm())
            bad_wasm = Path(td, "bad.wasm")
            bad_wasm.write_bytes(b"not wasm")
            with redirect_stdout(StringIO()):
                self.assertEqual(es.main(["--wasm", str(good_wasm)]), 0)
            with redirect_stdout(StringIO()):
                self.assertEqual(es.main(["--wasm", str(bad_wasm)]), 1)

    def test_cli_input_errors(self):
        with tempfile.TemporaryDirectory() as td:
            err = StringIO()
            with redirect_stderr(err):
                rc = es.main(["--registry", str(Path(td, "missing"))])
            self.assertEqual(rc, 2)
            self.assertIn("not found", err.getvalue())
            err = StringIO()
            with redirect_stderr(err):
                rc = es.main(["--sandbox", str(Path(td, "missing.json"))])
            self.assertEqual(rc, 2)
            bad = Path(td, "bad.json")
            bad.write_text("{oops", encoding="utf-8")
            err = StringIO()
            with redirect_stderr(err):
                rc = es.main(["--sandbox", str(bad)])
            self.assertEqual(rc, 2)
            listfile = Path(td, "list.json")
            listfile.write_text("[]", encoding="utf-8")
            err = StringIO()
            with redirect_stderr(err):
                rc = es.main(["--sandbox", str(listfile)])
            self.assertEqual(rc, 2)
            self.assertIn("must be an object", err.getvalue())
            err = StringIO()
            with redirect_stderr(err):
                rc = es.main(["--json"])
            self.assertEqual(rc, 2)
            self.assertIn("provide at least one", err.getvalue())

    def test_module_token(self):
        self.assertEqual(es.PASS_TOKEN, "WHISP2_142_OK")


if __name__ == "__main__":
    unittest.main()
