"""Security audit of package registry & WASM sandbox (WHISP2-142).

Whisper Lang v2.0 Pillar 4 ecosystem security tooling. Audits:

  * **Registry directory** (``index.json`` + ``archives/`` as produced by
    ``pkg_registry.RegistryStore``): invalid/traversal package names and
    archive paths, missing archives, SHA-256 format/mismatch, optional
    signature format, orphan archives, shared archives.
  * **Package archives** (``tar.gz``) without extracting: path traversal
    members, symlinks/hardlinks/special files, dangerous executable
    extensions, oversized members/totals/member counts, corrupt archives,
    install hooks in ``whisper_pkg.json`` and risky source code tokens
    (eval/exec/os.system/subprocess/ctypes/pickle...).
  * **WASM sandbox policy** (JSON/dict): weak mode, invalid/too-high timeout,
    memory or output limits, enabled filesystem/network/env/host-import/FFI/
    shell/eval capabilities, dangerous allowed imports.
  * **WASM binaries**: magic/version checks, real LEB128 section parsing,
    truncation detection, dangerous host imports (exec/spawn/socket/fs...),
    excessive linear memory pages, start section presence; ``summarize_wasm``.

Findings carry stable rule ids, severity (critical/high/medium/low/info),
category, target, evidence and remediation. ``AuditReport`` aggregates,
formats text/JSON and gates via ``--fail-on``.

CLI::

    python eco_security.py --registry DIR [--sandbox policy.json]
                           [--wasm file.wasm ...] [--fail-on high]
                           [--json] [--report-out FILE]

Exit codes: 0 gate passed, 1 findings at/above fail-on, 2 input error.
No arguments runs the bundled unittest suite and prints ``WHISP2_142_OK``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

PASS_TOKEN = "WHISP2_142_OK"

SEVERITIES = ("critical", "high", "medium", "low", "info")
_SEVERITY_RANK = {"critical": 4, "high": 3, "medium": 2, "low": 1, "info": 0}

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_MB = 1024 * 1024

_EXECUTABLE_SEVERITY = {
    ".exe": "high", ".dll": "medium", ".so": "medium", ".dylib": "medium",
    ".bat": "medium", ".cmd": "medium", ".ps1": "medium", ".sh": "low",
    ".msi": "high", ".scr": "high", ".com": "high", ".vbs": "medium",
    ".jar": "medium", ".lnk": "medium",
}

_RISKY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("eval", re.compile(r"\beval\s*\(")),
    ("exec", re.compile(r"\bexec\s*\(")),
    ("__import__", re.compile(r"\b__import__\s*\(")),
    ("os.system", re.compile(r"\bos\.system\s*\(")),
    ("os.popen", re.compile(r"\bos\.popen\s*\(")),
    ("subprocess", re.compile(r"\bsubprocess\b")),
    ("ctypes", re.compile(r"\bctypes\b")),
    ("socket", re.compile(r"\bsocket\b")),
    ("pickle.loads", re.compile(r"\bpickle\.loads\s*\(")),
    ("marshal.loads", re.compile(r"\bmarshal\.loads\s*\(")),
    ("base64.decode", re.compile(r"\bb64decode\s*\(")),
]

_SOURCE_SUFFIXES = {".py", ".wh", ".sh", ".js", ".ps1", ".bat", ".cmd", ".rb"}

DEFAULT_SANDBOX_POLICY: dict[str, Any] = {
    "mode": "strict",
    "timeout_s": 5.0,
    "memory_mb": 256,
    "max_output_bytes": 65536,
    "max_steps": 100000,
    "allow_filesystem": False,
    "allow_network": False,
    "allow_env": False,
    "allow_host_imports": False,
    "allow_ffi": False,
    "allow_shell": False,
    "allow_eval": False,
    "allow_unsafe_syscalls": False,
    "allowed_imports": [],
}

_KNOWN_POLICY_KEYS = set(DEFAULT_SANDBOX_POLICY)

_DANGEROUS_CAPABILITIES = {
    "fs", "filesystem", "file", "net", "network", "socket", "os", "process",
    "child_process", "env", "exec", "shell", "ffi", "ctypes", "subprocess",
}

_DANGEROUS_WASM_IMPORT_TOKENS = (
    "exec", "system", "popen", "spawn", "shell", "eval", "connect", "socket",
    "bind", "listen", "unlink", "rmdir", "chmod", "chown", "fork", "environ",
    "getenv", "setenv", "read_file", "write_file", "fopen", "truncate",
    "deletefile", "createdir", "process",
)

_WASM_SECTION_NAMES = {
    0: "custom", 1: "type", 2: "import", 3: "function", 4: "table",
    5: "memory", 6: "global", 7: "export", 8: "start", 9: "element",
    10: "code", 11: "data", 12: "data_count",
}


class SecurityError(ValueError):
    """Invalid input to the security auditor."""


@dataclass
class Finding:
    id: str
    severity: str
    category: str
    message: str
    target: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    remediation: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise SecurityError("finding id must be non-empty")
        if self.severity not in _SEVERITY_RANK:
            raise SecurityError(f"invalid severity: {self.severity!r}")
        if not isinstance(self.category, str) or not self.category:
            raise SecurityError("finding category must be non-empty")

    @property
    def rank(self) -> int:
        return _SEVERITY_RANK[self.severity]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "severity": self.severity,
            "category": self.category,
            "message": self.message,
            "target": self.target,
            "evidence": self.evidence,
            "remediation": self.remediation,
        }


@dataclass
class AuditReport:
    findings: list[Finding] = field(default_factory=list)

    def add(self, findings: Sequence[Finding]) -> None:
        self.findings.extend(findings)

    def sorted_findings(self) -> list[Finding]:
        return sorted(self.findings,
                      key=lambda f: (-f.rank, f.id, f.target, f.message))

    @property
    def highest_severity(self) -> Optional[str]:
        if not self.findings:
            return None
        return max(self.findings, key=lambda f: f.rank).severity

    @property
    def clean(self) -> bool:
        return not self.findings

    def counts(self) -> dict[str, int]:
        by_sev = {s: 0 for s in SEVERITIES}
        by_cat: dict[str, int] = {}
        for f in self.findings:
            by_sev[f.severity] += 1
            by_cat[f.category] = by_cat.get(f.category, 0) + 1
        return {"by_severity": by_sev, "by_category": by_cat, "total": len(self.findings)}

    def exit_code(self, fail_on: str = "high") -> int:
        if fail_on == "never":
            return 0
        if fail_on not in _SEVERITY_RANK:
            raise SecurityError(f"invalid fail-on threshold: {fail_on!r}")
        threshold = _SEVERITY_RANK[fail_on]
        return 1 if any(f.rank >= threshold for f in self.findings) else 0

    def as_dict(self, fail_on: str = "high") -> dict[str, Any]:
        counts = self.counts()
        return {
            "findings": [f.to_dict() for f in self.sorted_findings()],
            "summary": {
                "total": counts["total"],
                "by_severity": counts["by_severity"],
                "by_category": counts["by_category"],
                "highest": self.highest_severity,
                "clean": self.clean,
                "fail_on": fail_on,
                "exit_code": self.exit_code(fail_on),
            },
        }

    def format_text(self, fail_on: str = "high") -> str:
        lines: list[str] = []
        for f in self.sorted_findings():
            line = f"[{f.severity.upper()}] {f.id}"
            if f.target:
                line += f" {f.target}"
            line += f": {f.message}"
            lines.append(line)
            if f.remediation:
                lines.append(f"    fix: {f.remediation}")
        if not lines:
            lines.append("no findings: audit clean")
        counts = self.counts()
        lines.append("")
        lines.append("summary: " + ", ".join(
            f"{s}={counts['by_severity'][s]}" for s in SEVERITIES
            if counts["by_severity"][s] or s in ("critical", "high"))
            + f"; total={counts['total']}; gate fail-on={fail_on}")
        return "\n".join(lines)


# ---- source code scanning ---------------------------------------------------------

def scan_source_text(text: str) -> list[str]:
    """Return sorted risky token names found in source text."""
    if not isinstance(text, str):
        raise SecurityError("source text must be a string")
    found: set[str] = set()
    for token, pattern in _RISKY_PATTERNS:
        if pattern.search(text):
            found.add(token)
    return sorted(found)


# ---- registry audit -----------------------------------------------------------------

def _is_traversal_name(name: str) -> bool:
    norm = name.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        return True
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    return ".." in parts


def _safe_read_tar_member(tar: tarfile.TarFile, member: tarfile.TarInfo,
                          limit: int = 256 * 1024) -> bytes:
    fh = tar.extractfile(member)
    if fh is None:
        return b""
    try:
        return fh.read(limit)
    finally:
        fh.close()


def audit_archive(path: str | Path, label: str = "", *,
                  max_total_mb: int = 50, max_file_mb: int = 10,
                  max_members: int = 2000) -> list[Finding]:
    """Inspect a tar.gz package archive without extracting it."""
    path = Path(path)
    target = label or path.name
    findings: list[Finding] = []
    try:
        tar = tarfile.open(path, "r:gz")
    except (tarfile.TarError, OSError, EOFError) as exc:
        return [Finding(
            "ARCHIVE_CORRUPT", "high", "archive",
            f"cannot read tar.gz archive: {exc}", target=target,
            remediation="re-publish the archive and verify checksum")]
    try:
        try:
            members = tar.getmembers()
        except (tarfile.TarError, OSError, EOFError) as exc:
            return [Finding(
                "ARCHIVE_CORRUPT", "high", "archive",
                f"cannot enumerate archive members: {exc}", target=target,
                remediation="re-publish the archive and verify checksum")]
        total_size = 0
        if len(members) > max_members:
            findings.append(Finding(
                "ARCHIVE_TOO_MANY_MEMBERS", "low", "archive",
                f"archive has {len(members)} members (limit {max_members})",
                target=target, evidence={"members": len(members), "limit": max_members}))
        for m in members:
            name = m.name
            member_target = f"{target}:{name}"
            norm = name.replace("\\", "/")
            if _is_traversal_name(name):
                findings.append(Finding(
                    "ARCHIVE_PATH_TRAVERSAL", "critical", "archive",
                    f"archive member escapes package root: {name!r}",
                    target=member_target,
                    remediation="reject the upload and remove traversal members"))
                continue
            if m.issym() or m.islnk():
                findings.append(Finding(
                    "ARCHIVE_LINK", "high", "archive",
                    f"archive contains {'symlink' if m.issym() else 'hardlink'} "
                    f"member {name!r} -> {m.linkname!r}",
                    target=member_target, evidence={"linkname": m.linkname},
                    remediation="package sources must not contain links"))
                continue
            if m.ischr() or m.isblk() or m.isfifo():
                findings.append(Finding(
                    "ARCHIVE_SPECIAL_FILE", "high", "archive",
                    f"archive contains special device/FIFO member {name!r}",
                    target=member_target,
                    remediation="remove special files from the package"))
                continue
            if not m.isfile():
                continue
            total_size += m.size
            if m.size > max_file_mb * _MB:
                findings.append(Finding(
                    "ARCHIVE_MEMBER_TOO_LARGE", "medium", "archive",
                    f"member {name!r} is {m.size} bytes (limit {max_file_mb} MiB)",
                    target=member_target, evidence={"size": m.size, "limit_mb": max_file_mb}))
            ext = Path(norm).suffix.lower()
            if ext in _EXECUTABLE_SEVERITY:
                findings.append(Finding(
                    "ARCHIVE_EXECUTABLE", _EXECUTABLE_SEVERITY[ext], "archive",
                    f"archive ships executable/binary file {name!r}",
                    target=member_target, evidence={"extension": ext},
                    remediation="ship auditable source only; avoid prebuilt binaries"))
            base = norm.rsplit("/", 1)[-1].lower()
            if base == "whisper_pkg.json":
                try:
                    raw = _safe_read_tar_member(tar, m)
                    meta = json.loads(raw.decode("utf-8"))
                except (ValueError, UnicodeDecodeError, OSError):
                    findings.append(Finding(
                        "ARCHIVE_MANIFEST_INVALID", "medium", "archive",
                        f"whisper_pkg.json is not valid JSON in {name!r}",
                        target=member_target))
                else:
                    if isinstance(meta, dict):
                        hooks = sorted(k for k in ("install", "postinstall", "preinstall",
                                                   "scripts", "hooks") if meta.get(k))
                        if hooks:
                            findings.append(Finding(
                                "ARCHIVE_INSTALL_HOOK", "high", "archive",
                                f"whisper_pkg.json declares install hooks: {', '.join(hooks)}",
                                target=member_target, evidence={"keys": hooks},
                                remediation="remove install hooks; publish must be declarative"))
            elif ext in _SOURCE_SUFFIXES:
                try:
                    raw = _safe_read_tar_member(tar, m)
                    text = raw.decode("utf-8", errors="replace")
                except (OSError, tarfile.TarError):
                    text = ""
                tokens = scan_source_text(text)
                if tokens:
                    findings.append(Finding(
                        "ARCHIVE_RISKY_CODE", "medium", "archive",
                        f"source {name!r} uses risky constructs: {', '.join(tokens)}",
                        target=member_target, evidence={"tokens": tokens},
                        remediation="review the code; sandbox must block these APIs"))
        if total_size > max_total_mb * _MB:
            findings.append(Finding(
                "ARCHIVE_TOO_LARGE", "medium", "archive",
                f"uncompressed archive size {total_size} bytes exceeds {max_total_mb} MiB",
                target=target, evidence={"size": total_size, "limit_mb": max_total_mb}))
    finally:
        tar.close()
    return findings


def audit_registry_dir(root: str | Path, *,
                       require_signatures: bool = False,
                       max_total_mb: int = 50, max_file_mb: int = 10,
                       max_members: int = 2000) -> list[Finding]:
    """Audit a file-backed package registry directory."""
    root_path = Path(root)
    if not root_path.is_dir():
        raise SecurityError(f"registry directory not found: {root_path}")
    findings: list[Finding] = []
    index_path = root_path / "index.json"
    if not index_path.is_file():
        return [Finding(
            "REG_INDEX_MISSING", "high", "registry",
            "registry index.json is missing", target=str(root_path),
            remediation="restore the registry index or re-publish packages")]
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        return [Finding(
            "REG_INDEX_INVALID", "high", "registry",
            f"registry index.json is unreadable: {exc}", target=str(index_path),
            remediation="repair or regenerate index.json")]
    if not isinstance(index, dict):
        return [Finding(
            "REG_INDEX_INVALID", "high", "registry",
            "registry index.json must be a JSON object", target=str(index_path))]

    archives_dir = root_path / "archives"
    archives_resolved = archives_dir.resolve()
    referenced: set[str] = set()

    for pkg_name in sorted(index):
        versions = index[pkg_name]
        pkg_target = str(pkg_name)
        if not isinstance(pkg_name, str) or not _NAME_RE.match(pkg_name):
            severity = "critical" if isinstance(pkg_name, str) and _is_traversal_name(pkg_name) else "high"
            rule = "REG_PACKAGE_NAME_TRAVERSAL" if severity == "critical" else "REG_PACKAGE_NAME_INVALID"
            findings.append(Finding(
                rule, severity, "registry",
                f"invalid package name in index: {pkg_name!r}", target=pkg_target,
                remediation="package names must match [A-Za-z0-9][A-Za-z0-9._-]*"))
            continue
        if not isinstance(versions, dict):
            findings.append(Finding(
                "REG_MANIFEST_MALFORMED", "medium", "registry",
                f"versions entry for {pkg_name!r} must be an object", target=pkg_target))
            continue
        for ver in sorted(versions, key=str):
            manifest = versions[ver]
            label = f"{pkg_name}@{ver}"
            if not isinstance(ver, str) or not _VERSION_RE.match(ver):
                findings.append(Finding(
                    "REG_VERSION_INVALID", "medium", "registry",
                    f"invalid version key {ver!r} for {pkg_name}", target=label))
            if not isinstance(manifest, dict):
                findings.append(Finding(
                    "REG_MANIFEST_MALFORMED", "medium", "registry",
                    "manifest entry must be an object", target=label))
                continue
            archive_name = manifest.get("archive_name") or f"{pkg_name}-{ver}.tar.gz"
            if not isinstance(archive_name, str) or _is_traversal_name(archive_name):
                findings.append(Finding(
                    "REG_ARCHIVE_TRAVERSAL", "critical", "registry",
                    f"archive_name escapes archives directory: {archive_name!r}",
                    target=label,
                    remediation="archive_name must be a plain file name"))
                continue
            if archive_name in referenced:
                findings.append(Finding(
                    "REG_ARCHIVE_SHARED", "medium", "registry",
                    f"archive {archive_name!r} is referenced by multiple manifests",
                    target=label))
            referenced.add(archive_name)
            archive_path = archives_dir / archive_name
            if not archive_path.is_file():
                findings.append(Finding(
                    "REG_ARCHIVE_MISSING", "high", "registry",
                    f"archive {archive_name!r} is missing from archives/",
                    target=label,
                    remediation="re-upload the archive or remove the dangling entry"))
                continue
            try:
                in_archives = archive_path.resolve().is_relative_to(archives_resolved)
            except OSError:
                in_archives = False
            if not in_archives:
                findings.append(Finding(
                    "REG_ARCHIVE_TRAVERSAL", "critical", "registry",
                    f"archive {archive_name!r} resolves outside archives/",
                    target=label))
                continue
            declared = manifest.get("sha256")
            if not declared:
                findings.append(Finding(
                    "REG_SHA_MISSING", "high", "registry",
                    "manifest has no sha256 checksum", target=label))
            elif not isinstance(declared, str) or not _SHA_RE.match(declared.lower()):
                findings.append(Finding(
                    "REG_SHA_MALFORMED", "high", "registry",
                    f"sha256 is not 64 hex characters: {declared!r}", target=label))
            else:
                import hashlib
                h = hashlib.sha256()
                with archive_path.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(65536), b""):
                        h.update(chunk)
                actual = h.hexdigest()
                if actual != declared.lower():
                    findings.append(Finding(
                        "REG_SHA_MISMATCH", "critical", "registry",
                        "archive checksum does not match manifest sha256",
                        target=label,
                        evidence={"expected": declared.lower(), "actual": actual},
                        remediation="treat the archive as tampered; re-publish and re-sign"))
            signature = manifest.get("signature")
            if require_signatures and not signature:
                findings.append(Finding(
                    "REG_UNSIGNED", "low", "registry",
                    "manifest is not signed (require_signatures=True)", target=label))
            elif signature is not None and not _valid_signature(signature):
                findings.append(Finding(
                    "REG_SIGNATURE_MALFORMED", "medium", "registry",
                    "manifest signature is not a hex or base64 digest",
                    target=label))
            findings.extend(audit_archive(
                archive_path, label=label, max_total_mb=max_total_mb,
                max_file_mb=max_file_mb, max_members=max_members))

    if archives_dir.is_dir():
        for entry in sorted(archives_dir.iterdir()):
            if entry.is_file() and entry.name not in referenced:
                findings.append(Finding(
                    "REG_ORPHAN_ARCHIVE", "low", "registry",
                    f"archive {entry.name!r} is not referenced by index.json",
                    target=str(entry.name),
                    remediation="remove unreferenced archives from the registry"))
    return findings


def _valid_signature(signature: Any) -> bool:
    if not isinstance(signature, str):
        return False
    sig = signature.strip()
    if len(sig) == 64 and re.match(r"^[0-9a-fA-F]{64}$", sig):
        return True
    if len(sig) >= 32 and re.match(r"^[A-Za-z0-9+/=_-]+$", sig):
        return True
    return False


# ---- sandbox policy audit -----------------------------------------------------------

def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def audit_sandbox_policy(policy: Mapping[str, Any]) -> list[Finding]:
    """Audit a WASM/wh sandbox policy dictionary."""
    if not isinstance(policy, Mapping):
        raise SecurityError("sandbox policy must be a mapping")
    findings: list[Finding] = []

    for key in sorted(set(policy) - _KNOWN_POLICY_KEYS):
        findings.append(Finding(
            "SANDBOX_UNKNOWN_KEY", "low", "sandbox",
            f"unknown policy key {key!r}", target=str(key)))

    mode = policy.get("mode")
    if mode is None:
        findings.append(Finding(
            "SANDBOX_MODE_DEFAULT", "low", "sandbox",
            "policy does not set mode; sandbox should run in strict mode",
            remediation="set \"mode\": \"strict\""))
    elif not isinstance(mode, str) or mode.lower() not in ("strict", "enforce"):
        findings.append(Finding(
            "SANDBOX_MODE_WEAK", "medium", "sandbox",
            f"policy mode {mode!r} is not strict/enforce", target=str(mode),
            remediation="set \"mode\": \"strict\""))

    timeout = policy.get("timeout_s")
    if timeout is None:
        findings.append(Finding("SANDBOX_TIMEOUT_DEFAULT", "low", "sandbox",
                                "no timeout_s configured; a default would be assumed"))
    elif not _is_number(timeout) or timeout <= 0:
        findings.append(Finding(
            "SANDBOX_TIMEOUT_INVALID", "high", "sandbox",
            f"timeout_s must be a positive number, got {timeout!r}"))
    elif timeout > 30:
        findings.append(Finding(
            "SANDBOX_TIMEOUT_TOO_HIGH", "medium", "sandbox",
            f"timeout_s={timeout} exceeds 30s safety ceiling",
            evidence={"timeout_s": timeout}))

    memory = policy.get("memory_mb")
    if memory is None:
        findings.append(Finding("SANDBOX_MEMORY_DEFAULT", "low", "sandbox",
                                "no memory_mb configured; a default would be assumed"))
    elif not _is_number(memory) or memory <= 0:
        findings.append(Finding(
            "SANDBOX_MEMORY_INVALID", "high", "sandbox",
            f"memory_mb must be a positive number, got {memory!r}"))
    elif memory > 1024:
        findings.append(Finding(
            "SANDBOX_MEMORY_TOO_HIGH", "medium", "sandbox",
            f"memory_mb={memory} exceeds 1024 MiB ceiling",
            evidence={"memory_mb": memory}))

    output = policy.get("max_output_bytes")
    if output is None:
        findings.append(Finding("SANDBOX_OUTPUT_DEFAULT", "low", "sandbox",
                                "no max_output_bytes configured"))
    elif not _is_number(output) or output <= 0:
        findings.append(Finding(
            "SANDBOX_OUTPUT_INVALID", "high", "sandbox",
            f"max_output_bytes must be positive, got {output!r}"))
    elif output > 10 * _MB:
        findings.append(Finding(
            "SANDBOX_OUTPUT_TOO_HIGH", "medium", "sandbox",
            f"max_output_bytes={output} exceeds 10 MiB ceiling",
            evidence={"max_output_bytes": output}))

    steps = policy.get("max_steps")
    if steps is not None and (not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0):
        findings.append(Finding(
            "SANDBOX_MAX_STEPS_INVALID", "medium", "sandbox",
            f"max_steps must be a positive integer, got {steps!r}"))

    flags = [
        ("allow_filesystem", "SANDBOX_FILESYSTEM_ENABLED", "high",
         "filesystem access is enabled for sandboxed code"),
        ("allow_network", "SANDBOX_NETWORK_ENABLED", "high",
         "network access is enabled for sandboxed code"),
        ("allow_env", "SANDBOX_ENV_ENABLED", "medium",
         "environment variable access is enabled for sandboxed code"),
        ("allow_host_imports", "SANDBOX_HOST_IMPORTS_ENABLED", "high",
         "arbitrary host imports are enabled for sandboxed code"),
        ("allow_ffi", "SANDBOX_FFI_ENABLED", "high",
         "FFI access is enabled for sandboxed code"),
        ("allow_shell", "SANDBOX_SHELL_ENABLED", "critical",
         "shell execution is enabled for sandboxed code"),
        ("allow_eval", "SANDBOX_EVAL_ENABLED", "critical",
         "dynamic eval is enabled for sandboxed code"),
        ("allow_unsafe_syscalls", "SANDBOX_UNSAFE_SYSCALLS", "critical",
         "unsafe syscalls are enabled for sandboxed code"),
    ]
    for key, rule, severity, message in flags:
        if key not in policy:
            continue
        value = policy[key]
        if not isinstance(value, bool):
            findings.append(Finding(
                "SANDBOX_FLAG_INVALID", "medium", "sandbox",
                f"{key} must be a boolean, got {value!r}", target=key))
        elif value:
            findings.append(Finding(
                rule, severity, "sandbox", message, target=key,
                evidence={key: True},
                remediation=f"set \"{key}\": false unless explicitly required"))

    imports = policy.get("allowed_imports", [])
    if not isinstance(imports, (list, tuple, set)):
        findings.append(Finding(
            "SANDBOX_IMPORTS_INVALID", "medium", "sandbox",
            f"allowed_imports must be a list of strings, got {type(imports).__name__}"))
    else:
        for item in sorted(str(x) for x in imports):
            if item.strip().lower() in _DANGEROUS_CAPABILITIES:
                findings.append(Finding(
                    "SANDBOX_DANGEROUS_IMPORT", "high", "sandbox",
                    f"allowed_imports grants dangerous capability {item!r}",
                    target=item,
                    remediation="remove host/OS capabilities from allowed_imports"))
    return findings


# ---- WASM binary audit ---------------------------------------------------------------

def _read_uleb(data: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(data):
            raise SecurityError("truncated LEB128 value")
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7
        if shift > 35:
            raise SecurityError("LEB128 value too long")


def _read_name(data: bytes, pos: int) -> tuple[str, int]:
    length, pos = _read_uleb(data, pos)
    end = pos + length
    if end > len(data):
        raise SecurityError("truncated name in WASM binary")
    try:
        text = data[pos:end].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SecurityError(f"invalid UTF-8 name in WASM binary: {exc}") from exc
    return text, end


def _read_limits(data: bytes, pos: int) -> tuple[dict[str, int], int]:
    if pos >= len(data):
        raise SecurityError("truncated limits in WASM binary")
    flags = data[pos]
    pos += 1
    minimum, pos = _read_uleb(data, pos)
    limits: dict[str, int] = {"min": minimum}
    if flags & 0x01:
        maximum, pos = _read_uleb(data, pos)
        limits["max"] = maximum
    return limits, pos


def parse_wasm(data: bytes) -> dict[str, Any]:
    """Parse a WASM binary enough to summarize imports/memory/exports."""
    if not isinstance(data, (bytes, bytearray)):
        raise SecurityError("WASM data must be bytes")
    data = bytes(data)
    info: dict[str, Any] = {
        "valid": False, "version": None, "sections": [], "imports": [],
        "exports": [], "functions": 0, "memory_pages": None,
        "memory_max": None, "start_function": None,
    }
    if len(data) < 4 or data[:4] != b"\x00asm":
        raise SecurityError("bad WASM magic")
    info["valid"] = True
    if len(data) < 8:
        raise SecurityError("truncated WASM header")
    info["version"] = int.from_bytes(data[4:8], "little")
    pos = 8
    while pos < len(data):
        section_id = data[pos]
        pos += 1
        size, pos = _read_uleb(data, pos)
        end = pos + size
        if end > len(data):
            raise SecurityError("truncated WASM section")
        payload = data[pos:end]
        info["sections"].append(section_id)
        try:
            if section_id == 2:
                count, p = _read_uleb(payload, 0)
                imports: list[tuple[str, str, int]] = []
                for _ in range(count):
                    module, p = _read_name(payload, p)
                    field_name, p = _read_name(payload, p)
                    if p >= len(payload):
                        raise SecurityError("truncated import entry")
                    kind = payload[p]
                    p += 1
                    if kind == 0:
                        _, p = _read_uleb(payload, p)
                    elif kind == 1:
                        if p >= len(payload):
                            raise SecurityError("truncated table import")
                        p += 1
                        _, p = _read_limits(payload, p)
                    elif kind == 2:
                        _, p = _read_limits(payload, p)
                    elif kind == 3:
                        if p + 2 > len(payload):
                            raise SecurityError("truncated global import")
                        p += 2
                    else:
                        raise SecurityError(f"unknown import kind {kind}")
                    imports.append((module, field_name, kind))
                info["imports"] = imports
            elif section_id == 3:
                count, _ = _read_uleb(payload, 0)
                info["functions"] = count
            elif section_id == 5:
                count, p = _read_uleb(payload, 0)
                pages = None
                max_pages = None
                for _ in range(count):
                    limits, p = _read_limits(payload, p)
                    if pages is None:
                        pages = limits["min"]
                        max_pages = limits.get("max")
                info["memory_pages"] = pages
                info["memory_max"] = max_pages
            elif section_id == 7:
                count, p = _read_uleb(payload, 0)
                exports: list[str] = []
                for _ in range(count):
                    name, p = _read_name(payload, p)
                    if p + 1 > len(payload):
                        raise SecurityError("truncated export entry")
                    p += 1
                    _, p = _read_uleb(payload, p)
                    exports.append(name)
                info["exports"] = exports
            elif section_id == 8:
                index, _ = _read_uleb(payload, 0)
                info["start_function"] = index
        except SecurityError:
            raise
        except Exception as exc:  # malformed payload inside valid section
            raise SecurityError(f"malformed WASM section {section_id}: {exc}") from exc
        pos = end
    return info


def summarize_wasm(data: bytes) -> dict[str, Any]:
    """Summarize a WASM binary; reports ``valid: False`` for bad magic."""
    try:
        return parse_wasm(data)
    except SecurityError as exc:
        return {"valid": False, "error": str(exc), "version": None,
                "sections": [], "imports": [], "exports": [],
                "functions": 0, "memory_pages": None, "memory_max": None,
                "start_function": None}


def audit_wasm_bytes(data: bytes, *, label: str = "<wasm>",
                     max_memory_pages: int = 256,
                     allowed_imports: Optional[Sequence[str]] = None) -> list[Finding]:
    """Audit WASM module binary for sandbox safety."""
    if not isinstance(data, (bytes, bytearray)):
        raise SecurityError("WASM data must be bytes")
    data = bytes(data)
    if len(data) < 4 or data[:4] != b"\x00asm":
        return [Finding(
            "WASM_BAD_MAGIC", "high", "wasm",
            "file does not start with WASM magic \\0asm", target=label,
            remediation="reject the file; it is not a WASM module")]
    if len(data) < 8:
        return [Finding(
            "WASM_TRUNCATED", "high", "wasm",
            "WASM header truncated before version field", target=label)]
    version = int.from_bytes(data[4:8], "little")
    if version != 1:
        return [Finding(
            "WASM_BAD_VERSION", "high", "wasm",
            f"unsupported WASM binary version {version}", target=label,
            evidence={"version": version})]
    allowed = set(allowed_imports or ())
    try:
        info = parse_wasm(data)
    except SecurityError as exc:
        return [Finding(
            "WASM_TRUNCATED" if "truncated" in str(exc) else "WASM_MALFORMED",
            "high", "wasm", f"invalid WASM binary: {exc}", target=label)]
    findings: list[Finding] = []
    for module, field_name, kind in info["imports"]:
        if kind != 0:
            continue
        spec = f"{module}::{field_name}"
        if spec in allowed or field_name in allowed:
            continue
        lowered = field_name.lower()
        matched = [tok for tok in _DANGEROUS_WASM_IMPORT_TOKENS if tok in lowered]
        if matched:
            findings.append(Finding(
                "WASM_DANGEROUS_IMPORT", "high", "wasm",
                f"module imports dangerous host function {spec}",
                target=f"{label}:{spec}",
                evidence={"module": module, "field": field_name, "tokens": matched},
                remediation="deny this import in the sandbox policy or remove it"))
    if info["memory_pages"] is not None and info["memory_pages"] > max_memory_pages:
        findings.append(Finding(
            "WASM_MEMORY_EXCESSIVE", "medium", "wasm",
            f"linear memory minimum {info['memory_pages']} pages exceeds "
            f"{max_memory_pages} page limit",
            target=label,
            evidence={"pages": info["memory_pages"], "limit": max_memory_pages},
            remediation="cap memory in the sandbox or reduce initial pages"))
    if info["start_function"] is not None:
        findings.append(Finding(
            "WASM_START_SECTION", "medium", "wasm",
            f"module defines a start function (index {info['start_function']}) "
            "that executes at instantiation",
            target=label, evidence={"function_index": info["start_function"]},
            remediation="audit the start function or require it to be absent"))
    return findings


def audit_wasm_file(path: str | Path, **kwargs: Any) -> list[Finding]:
    p = Path(path)
    if not p.is_file():
        raise SecurityError(f"WASM file not found: {p}")
    return audit_wasm_bytes(p.read_bytes(), label=str(p), **kwargs)


# ---- combined ecosystem audit --------------------------------------------------------

def audit_ecosystem(*, registry_dir: Optional[str | Path] = None,
                    sandbox_policy: Optional[Mapping[str, Any]] = None,
                    wasm_files: Optional[Sequence[str | Path]] = None,
                    require_signatures: bool = False,
                    allowed_wasm_imports: Optional[Sequence[str]] = None,
                    max_memory_pages: int = 256) -> AuditReport:
    findings: list[Finding] = []
    if registry_dir is not None:
        findings.extend(audit_registry_dir(registry_dir,
                                           require_signatures=require_signatures))
    if sandbox_policy is not None:
        findings.extend(audit_sandbox_policy(sandbox_policy))
    for wf in wasm_files or []:
        findings.extend(audit_wasm_file(wf, max_memory_pages=max_memory_pages,
                                        allowed_imports=allowed_wasm_imports))
    return AuditReport(findings)


# ---- CLI ------------------------------------------------------------------------------

def _run_self_tests() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[2] / "tests"
    suite = unittest.defaultTestLoader.discover(
        str(tests), pattern="test_whisp2_142_eco_security.py")
    if suite.countTestCases() == 0:
        print("no eco security tests discovered", file=sys.stderr)
        return 1
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    print(PASS_TOKEN + ": package registry and WASM sandbox security audit verified")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        return _run_self_tests()
    parser = argparse.ArgumentParser(
        prog="eco_security",
        description="Security audit of package registry & WASM sandbox")
    parser.add_argument("--registry", default=None, help="registry directory")
    parser.add_argument("--sandbox", default=None, help="sandbox policy JSON file")
    parser.add_argument("--wasm", nargs="*", default=None, help="WASM files to audit")
    parser.add_argument("--fail-on", default="high",
                        choices=["never"] + list(SEVERITIES))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--report-out", default=None)
    args = parser.parse_args(args_list)

    if not args.registry and not args.sandbox and not args.wasm:
        print("error: provide at least one of --registry, --sandbox, --wasm",
              file=sys.stderr)
        return 2
    try:
        findings: list[Finding] = []
        if args.registry:
            findings.extend(audit_registry_dir(args.registry))
        if args.sandbox:
            sp = Path(args.sandbox)
            if not sp.is_file():
                raise SecurityError(f"sandbox policy file not found: {sp}")
            policy = json.loads(sp.read_text(encoding="utf-8"))
            if not isinstance(policy, dict):
                raise SecurityError("sandbox policy JSON must be an object")
            findings.extend(audit_sandbox_policy(policy))
        for wf in args.wasm or []:
            findings.extend(audit_wasm_file(wf))
    except (SecurityError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report = AuditReport(findings)
    exit_code = report.exit_code(args.fail_on)
    if args.json:
        output = json.dumps(report.as_dict(args.fail_on), indent=2)
    else:
        output = report.format_text(args.fail_on)
    if args.report_out:
        try:
            Path(args.report_out).write_text(output, encoding="utf-8", newline="\n")
        except OSError as exc:
            print(f"error: cannot write report: {exc}", file=sys.stderr)
            return 2
    else:
        print(output)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
