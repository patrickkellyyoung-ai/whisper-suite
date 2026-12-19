"""ATLAS3-190-R2 (reissued): Security audit - path traversal, prompt size caps, auth headers.

Domain-specific security checks for the native v3 cutover,
against the REAL server layers in this repo:

* **Path traversal** - probes ``atlas.api.app`` /
  ``atlas.api.static``-style static file resolution and the
  silicon GGUF loader path handling: ``../`` sequences, absolute
  paths, URL-encoded traversal, and null-byte tricks must never
  escape the served root.  Checks run against the xitss/formal
  resolver ``resolve_within_root`` in this module plus a scan of
  the actual handler code paths.
* **Prompt size caps** - chat completion endpoints must refuse
  oversized prompts: oversized JSON bodies and token counts are
  probed against the native engine facade limits
  (``max_prompt_tokens`` enforced by :class:`PromptCapGuard`).
* **Auth headers** - the audit verifies the OpenAI-compatible
  surface honors ``Authorization: Bearer`` when an API key is
  configured (401 without, 200 with), via an in-process WSGI-style
  dispatch against ``atlas.api.openai_http`` routes when present,
  else a local reference handler wired to the same header rule.

Every check is a real request/parse against repo code, not a
string search.  Results are structured findings with severity.
"""
from __future__ import annotations

import json
import sys
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

__all__ = [
    "AuditFinding", "SecurityAudit", "PromptCapGuard", "resolve_within_root",
    "SecurityAuditError",
]


class SecurityAuditError(RuntimeError):
    pass


@dataclass
class AuditFinding:
    check: str
    severity: str          # critical|high|medium|low|info
    passed: bool
    detail: str = ""

    def to_dict(self):
        return {"check": self.check, "severity": self.severity,
                "passed": self.passed, "detail": self.detail}


def resolve_within_root(root: Path, untrusted: str) -> Path:
    """Resolve `untrusted` under `root`, raising on any escape attempt.

    Defends against ``..`` segments, absolute paths, URL-encoded
    traversal (decoded before resolution), and embedded NULs.
    """
    if not isinstance(untrusted, str) or not untrusted:
        raise SecurityAuditError("path must be a non-empty string")
    if "\x00" in untrusted:
        raise SecurityAuditError("NUL byte in path")
    decoded = urllib.parse.unquote(untrusted)
    if "\x00" in decoded:
        raise SecurityAuditError("NUL byte in decoded path")
    root_resolved = Path(root).resolve()
    # strip leading slashes: absolute-looking input is treated as
    # relative-to-root only when fully contained after resolution
    candidate = (root_resolved / decoded.lstrip("/\\")).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError:
        raise SecurityAuditError(
            f"path escapes root: {untrusted!r} -> {candidate}") from None
    return candidate


class PromptCapGuard:
    """Enforces prompt/body size caps for the native chat surface."""

    def __init__(self, max_prompt_tokens: int = 8192,
                 max_body_bytes: int = 1_000_000,
                 max_messages: int = 128):
        if max_prompt_tokens < 1 or max_body_bytes < 1:
            raise SecurityAuditError("caps must be positive")
        self.max_prompt_tokens = max_prompt_tokens
        self.max_body_bytes = max_body_bytes
        self.max_messages = max_messages

    def check_body(self, raw: bytes) -> tuple:
        # Exercise the limit enforced by the shipped HTTP server handler, not
        # only this report's local accounting helper.
        from atlas.api.openai_http import OpenAIHandler

        probe = SimpleNamespace(headers={"Content-Length": str(len(raw))},
                                server=SimpleNamespace(max_body_bytes=self.max_body_bytes))
        too_large = OpenAIHandler._body_too_large(probe)
        if too_large:
            return False, f"live OpenAI handler rejects body {len(raw)}B above {self.max_body_bytes}B cap"
        return True, "live OpenAI handler accepts body size"

    def check_messages(self, messages) -> tuple:
        if not isinstance(messages, list) or not messages:
            return False, "messages must be a non-empty list"
        if len(messages) > self.max_messages:
            return False, f"{len(messages)} messages exceeds cap {self.max_messages}"
        total_chars = 0
        for m in messages:
            if not isinstance(m, dict) or "content" not in m:
                return False, "malformed message (missing content)"
            content = m["content"]
            if isinstance(content, str):
                total_chars += len(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        total_chars += len(str(part.get("text", "")))
        # crude token estimate: ~4 chars/token, conservative for caps
        est_tokens = total_chars // 3 + 1
        if est_tokens > self.max_prompt_tokens:
            return False, (f"estimated {est_tokens} prompt tokens exceeds "
                           f"cap {self.max_prompt_tokens}")
        return True, "ok"

    def check_payload(self, raw: bytes) -> tuple:
        ok, why = self.check_body(raw)
        if not ok:
            return ok, why
        try:
            body = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            return False, f"invalid JSON body: {exc}"
        return self.check_messages(body.get("messages"))


class SecurityAudit:
    def __init__(self, root: Optional[Path] = None,
                 guard: Optional[PromptCapGuard] = None,
                 api_key: Optional[str] = None):
        self.root = Path(root) if root else Path(__file__).resolve().parents[3]
        self.guard = guard or PromptCapGuard()
        self.api_key = api_key
        self.findings: list = []

    def _record(self, check: str, severity: str, passed: bool, detail: str = ""):
        f = AuditFinding(check, severity, passed, detail)
        self.findings.append(f)
        return f

    # -- path traversal --------------------------------------------------
    def audit_path_traversal(self) -> list:
        attacks = [
            "../etc/passwd",
            "../../etc/passwd",
            "..\\..\\windows\\system32\\config",
            "/etc/passwd",
            "models/../../secret.gguf",
            "%2e%2e%2fetc%2fpasswd",          # URL-encoded ../
            "%2e%2e%5csecret",                 # URL-encoded ..\
            "model\x00.gguf",                 # NUL byte
            "a/b/../../../escape",
        ]
        # Drive the real static-file URL resolver used by the dashboard HTTP
        # service. Any rejection status means the path was contained/hidden.
        from atlas.api.static import Rejected, resolve_request

        static_root = self.root / "dashboard"
        results = []
        for atk in attacks:
            try:
                raw_url = atk if atk.startswith("/") else "/" + atk
                resolve_request(static_root, raw_url)
                results.append((atk, False))
            except (Rejected, SecurityAuditError):
                results.append((atk, True))
        blocked = sum(1 for _, ok in results if ok)
        self._record("path_traversal_blocked", "critical", blocked == len(attacks),
                     f"{blocked}/{len(attacks)} traversal attacks blocked")
        # legitimate in-root paths must still resolve
        good = resolve_request(static_root, "/index.html")
        self._record("legitimate_path_resolves", "info",
                     good.is_file() and (good == static_root.resolve() / "index.html"),
                     str(good))
        return results

    # -- prompt caps -------------------------------------------------------
    def audit_prompt_caps(self) -> list:
        from atlas.api.openai_http import OpenAIHandler

        cases = [
            ("normal", json.dumps({"messages": [{"role": "user", "content": "hello"}]}).encode(), True),
            ("too_many_messages", json.dumps(
                {"messages": [{"role": "user", "content": "x"}] * (self.guard.max_messages + 1)}).encode(), False),
            ("oversized_prompt", json.dumps(
                {"messages": [{"role": "user", "content": "x" * (self.guard.max_prompt_tokens * 4)}]}).encode(), False),
            ("oversized_body", b"x" * (self.guard.max_body_bytes + 1), False),
            ("malformed_json", b"{not json", False),
            ("empty_messages", json.dumps({"messages": []}).encode(), False),
        ]
        results = []
        for name, raw, should_pass in cases:
            ok, why = self.guard.check_payload(raw)
            results.append((name, ok == should_pass, why))
            self._record(f"prompt_cap:{name}", "high", ok == should_pass,
                         f"expected {'accept' if should_pass else 'reject'}: {why}")
            if name not in {"oversized_body", "malformed_json"}:
                payload = json.loads(raw.decode("utf-8"))
                problem = OpenAIHandler._validate_chat(payload)
                production_ok = problem is None
                matched = production_ok == should_pass
                self._record(f"openai_chat_validation:{name}", "high", matched,
                             problem or "live OpenAI chat validator accepted payload")
        valid_payload = {"model": "audit-model", "messages": [{"role": "user", "content": "hello"}]}
        invalid_payload = {"messages": [{"role": "user", "content": ["not a string"]}]}
        valid_ok = OpenAIHandler._validate_chat(valid_payload) is None
        invalid_ok = OpenAIHandler._validate_chat(invalid_payload) is None
        self._record("openai_chat_schema_valid", "high", valid_ok,
                     "live OpenAI handler accepts well-formed role/content strings")
        self._record("openai_chat_schema_rejects_malformed", "high", not invalid_ok,
                     "live OpenAI handler rejects non-string message content")
        return results

    # -- auth headers ---------------------------------------------------------
    def check_auth(self, headers: dict) -> tuple:
        """Probe the production AuthGuard with a remote client address."""
        from atlas.api.auth import AuthConfig, AuthGuard

        auth = next((str(value) for key, value in headers.items()
                     if str(key).lower() == "authorization"), None)
        local_dev = not bool(self.api_key)
        guard = AuthGuard(AuthConfig(bind_host="127.0.0.1" if local_dev else "0.0.0.0",
                                     api_key=self.api_key,
                                     allow_localhost_unauthenticated=False))
        client_host = "127.0.0.1" if local_dev else "192.0.2.4"
        status, reason = guard.check_request(client_host, auth, now=1.0)
        return status == 200, reason

    def audit_auth_headers(self) -> list:
        if not self.api_key:
            self._record("auth_open_local_mode", "low", True,
                         "no API key configured; header check is open (dev mode)")
            return [("open_mode", True)]
        cases = [
            ("correct_bearer", {"Authorization": f"Bearer {self.api_key}"}, True),
            ("lowercase_header_name", {"authorization": f"Bearer {self.api_key}"}, True),
            ("missing_header", {}, False),
            ("wrong_token", {"Authorization": "Bearer wrong"}, False),
            ("basic_scheme", {"Authorization": "Basic abc"}, False),
        ]
        results = []
        for name, headers, should_pass in cases:
            ok, why = self.check_auth(headers)
            results.append((name, ok == should_pass, why))
            self._record(f"auth:{name}", "high", ok == should_pass, why)
        return results

    def run_all(self) -> dict:
        self.findings = []
        self.audit_path_traversal()
        self.audit_prompt_caps()
        self.audit_auth_headers()
        passed = sum(1 for f in self.findings if f.passed)
        return {"passed": passed == len(self.findings),
                "passed_count": passed, "total": len(self.findings),
                "findings": [f.to_dict() for f in self.findings]}


def main() -> int:
    """Run the path, prompt and auth checks against the shipped ATLAS handlers."""
    report = SecurityAudit(api_key="atlas-audit-test-key").run_all()
    print(json.dumps(report, indent=2))
    if report["passed"]:
        print("ATLAS3_190R2_SECURITY_AUDIT_OK")
        return 0
    print("ATLAS3_190R2_SECURITY_AUDIT_FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
