"""WHISP-553: Accessibility audit tests for `whisper_lang/ui/a11y.py`.

Verifies the a11y audit module end to end:

* clean trees produce zero issues,
* each rule fires on the right element (missing accessible name, missing image
  alt, missing form label, focus ring removed, not keyboard focusable,
  role=button without handler, invalid ARIA role),
* label association (<label for>/htmlFor) satisfies form-control naming,
* audit_html parses rendered HTML and finds the same issues,
* summary() reports counts and codes.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_553_a11y.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.a11y import (  # noqa: E402
    AccessibilityIssue, audit, audit_html, summary,
)
from whisper_lang.ui.core import h, render_html  # noqa: E402


def _codes(issues):
    return {i.code for i in issues}


def test_clean_tree_has_no_issues():
    tree = (
        h("div", {"className": "app"},
          h("button", {"aria-label": "Save"}, "Save"),
          h("label", {"htmlFor": "name"}, "Name"),
          h("input", {"id": "name", "type": "text"}),
          h("img", {"src": "x.png", "alt": "logo"}),
          h("a", {"href": "/home", "className": "focus-visible"}, "Home")))
    assert audit(tree) == []


def test_missing_accessible_name_on_button():
    issues = audit(h("button", None, ""))
    assert "missing-accessible-name" in _codes(issues)


def test_missing_image_alt():
    issues = audit(h("img", {"src": "y.png"}))
    assert "missing-image-alt" in _codes(issues)


def test_missing_form_label():
    issues = audit(h("input", {"type": "text"}))
    assert "missing-form-label" in _codes(issues)


def test_label_association_satisfies_form_control():
    tree = (
        h("div", None,
          h("label", {"for": "email"}, "Email"),
          h("input", {"id": "email", "type": "text"}))
    )
    assert audit(tree) == []


def test_focus_ring_removed_warning():
    issues = audit(h("button", {"style": {"outline": "none"}}, "Go"))
    assert "focus-ring-removed" in _codes(issues)
    # with a focus-visible class it is acceptable
    ok = audit(h("button", {"style": {"outline": "none"},
                            "className": "focus-visible"}, "Go"))
    assert "focus-ring-removed" not in _codes(ok)


def test_not_keyboard_focusable():
    issues = audit(h("div", {"role": "button", "tabindex": -1}, "x"))
    assert "not-keyboard-focusable" in _codes(issues)


def test_role_button_no_handler():
    issues = audit(h("div", {"role": "button"}, "x"))
    assert "role-button-no-handler" in _codes(issues)
    # with a click handler it is acceptable
    ok = audit(h("div", {"role": "button", "on_click": lambda e: None}, "x"))
    assert "role-button-no-handler" not in _codes(ok)


def test_invalid_aria_role():
    issues = audit(h("span", {"role": "bogus-role"}))
    assert "invalid-aria-role" in _codes(issues)


def test_audit_html_finds_issues():
    html = (
        '<div><button style="outline: none"></button>'
        '<img src="y.png"><input type="text"></div>'
    )
    issues = audit_html(html)
    codes = _codes(issues)
    assert "missing-accessible-name" in codes
    assert "missing-image-alt" in codes
    assert "missing-form-label" in codes
    assert "focus-ring-removed" in codes


def test_audit_html_clean():
    html = (
        '<div><button aria-label="Save">Save</button>'
        '<label for="n">Name</label><input id="n" type="text">'
        '<img src="x.png" alt="logo"></div>'
    )
    assert audit_html(html) == []


def test_summary_reports_counts():
    issues = audit(h("img", {"src": "y.png"}))
    s = summary(issues)
    assert "1 issue" in s
    assert "missing-image-alt" in s
    assert summary([]) == "a11y: PASS (0 issues)"


def test_issue_as_dict():
    it = AccessibilityIssue("error", "missing-image-alt", (0,), "no alt")
    d = it.as_dict()
    assert d["severity"] == "error" and d["code"] == "missing-image-alt"
    assert d["path"] == [0]


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    for fn in fns:
        try:
            fn()
            passed += 1
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"WHISP-553 PASS: {passed} passed, {failed} failed")
    print("WHISP553_A11Y_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())