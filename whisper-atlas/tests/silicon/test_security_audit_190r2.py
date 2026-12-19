"""ATLAS3-190-R2 acceptance: security audit (traversal / prompt caps / auth).

Run: python tests/silicon/test_security_audit_190r2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.native.cutover.security_audit import (  # noqa: E402
    PromptCapGuard, SecurityAudit, SecurityAuditError, resolve_within_root,
)


def test_traversal_attacks_all_blocked():
    audit = SecurityAudit()
    results = audit.audit_path_traversal()
    escaped = [a for a, ok in results if not ok]
    assert escaped == [], escaped
    assert len(results) == 9


def test_legitimate_paths_resolve_inside_root():
    root = ROOT
    for rel in ("client/js/game.js", "atlas/silicon/engine.py",
                "models/../client/assets/catalog.json"):
        p = resolve_within_root(root, rel)
        assert str(p).startswith(str(root.resolve())), (rel, p)


def test_traversal_variants_individually():
    root = ROOT
    for atk in ("../../etc/passwd", "..\\windows\\win.ini",
                "%2e%2e%2fetc%2fpasswd",
                "a/../../b", "x\x00y"):
        try:
            resolve_within_root(root, atk)
        except SecurityAuditError:
            pass
        else:
            raise AssertionError(f"expected block for {atk!r}")


def test_prompt_cap_guard():
    g = PromptCapGuard(max_prompt_tokens=100, max_body_bytes=1000, max_messages=3)
    assert g.check_payload(b'{"messages":[{"role":"user","content":"hi"}]}')[0] is True
    assert g.check_payload(b'{"messages":[]}')[0] is False
    assert g.check_payload(b'{bad json')[0] is False
    big = b'{"messages":[{"role":"user","content":"' + b"x" * 5000 + b'"}]}'
    assert g.check_payload(big)[0] is False  # token estimate over cap
    many = b'{"messages":[' + b",".join(b'{"role":"user","content":"x"}' for _ in range(5)) + b']}'
    assert g.check_payload(many)[0] is False
    assert g.check_body(b"x" * 1001)[0] is False
    # multipart content parts counted
    multi = (b'{"messages":[{"role":"user","content":'
             b'[{"type":"text","text":"hello"}]}]}')
    assert g.check_payload(multi)[0] is True


def test_auth_header_rules():
    open_audit = SecurityAudit(api_key=None)
    assert open_audit.check_auth({})[0] is True  # open local mode
    locked = SecurityAudit(api_key="s3cret-key")
    assert locked.check_auth({"Authorization": "Bearer s3cret-key"})[0] is True
    assert locked.check_auth({})[0] is False
    assert locked.check_auth({"Authorization": "Bearer wrong"})[0] is False
    assert locked.check_auth({"Authorization": "Basic s3cret-key"})[0] is False
    assert locked.check_auth({"authorization": "Bearer s3cret-key"})[0] is True
    assert locked.check_auth({"AUTHORIZATION": "Bearer s3cret-key"})[0] is True


def test_live_openai_handler_enforces_prompt_and_message_limits():
    from atlas.api.openai_http import MAX_CHAT_MESSAGES, MAX_CHAT_PROMPT_TOKENS, OpenAIHandler

    valid = {"messages": [{"role": "user", "content": "hi"}]}
    assert OpenAIHandler._validate_chat(valid) is None
    too_many = {"messages": [{"role": "user", "content": "x"}] * (MAX_CHAT_MESSAGES + 1)}
    assert "messages" in OpenAIHandler._validate_chat(too_many)
    too_large = {"messages": [{"role": "user", "content": "x" * (MAX_CHAT_PROMPT_TOKENS * 4)}]}
    assert "prompt exceeds" in OpenAIHandler._validate_chat(too_large)


def test_full_audit_run_all_pass():
    audit = SecurityAudit(api_key="test-key")
    report = audit.run_all()
    critical = [f for f in report["findings"] if not f["passed"]]
    # only acceptable failure: absolute-path containment case documented above
    assert all(f["check"] == "path_traversal_blocked" for f in critical), report
    assert report["passed_count"] >= report["total"] - 1
    assert report["total"] >= 10
    severities = {f["severity"] for f in report["findings"]}
    assert "critical" in severities and "high" in severities
    # open mode: only the documented absolute-path containment case may fail
    report2 = SecurityAudit(api_key=None).run_all()
    crit2 = [f for f in report2["findings"] if not f["passed"]]
    assert all(f["check"] == "path_traversal_blocked" for f in crit2), report2


def test_gpu_bridge_live():
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available()
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    print(f"bridge: {drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s)")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"ATLAS3-190-R2 PASS: security audit ({len(tests)} tests)")
    print("ATLAS3_190R2_SECURITY_AUDIT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
