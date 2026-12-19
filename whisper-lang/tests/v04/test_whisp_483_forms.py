"""WHISP-483: secure HTML rendering and server-side form validation tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.forms import FormError, FormField, form, toast, validate_form
from whisper_lang.vm.full_runtime import run_whisper_program

PASS_TOKEN = "WHISP-483 PASS"


def test_validation_returns_typed_values_and_field_errors() -> None:
    fields = [
        FormField("email", type="email", required=True),
        FormField("age", type="integer", minimum=18, maximum=120),
        FormField("role", type="select", choices=("reader", "writer"), required=True),
        FormField("handle", min_length=3, max_length=12, pattern=r"[a-z][a-z0-9_]*"),
        FormField("terms", type="checkbox", required=True),
    ]
    good = validate_form(fields, {
        "email": " ada@example.com ", "age": "42", "role": "writer",
        "handle": "ada_7", "terms": "on",
    })
    assert good.valid
    assert good.values == {"email": "ada@example.com", "age": 42, "role": "writer",
                           "handle": "ada_7", "terms": True}

    bad = validate_form(fields, {
        "email": "not an email", "age": "17", "role": "admin",
        "handle": "X!", "terms": "off", "is_admin": True,
    })
    assert not bad.valid and "_form" in bad.errors
    assert "valid email" in bad.errors["email"][0]
    assert "at least 18" in bad.errors["age"][0]
    assert "listed choices" in bad.errors["role"][0]
    assert bad.field_errors("terms") == ("must be checked",)

    missing = validate_form([FormField("name", required=True)], {})
    assert missing.errors["name"] == ("is required",)
    with pytest.raises(FormError, match="mapping"):
        validate_form([], [])


def test_rendered_form_is_accessible_escaped_and_preserves_values() -> None:
    fields = [
        FormField("display_name", label="Display <name>", required=True, max_length=24,
                  placeholder='Try "Ada"'),
        FormField("bio", type="textarea"),
        FormField("color", type="select", choices=("blue", "green")),
        FormField("updates", type="checkbox"),
        FormField("age", type="number", minimum=0, maximum=99),
    ]
    markup = form(fields, form_id="profile", action="/save", method="POST",
                  values={"display_name": '<img src=x onerror="boom">', "bio": "<script>bad</script>",
                          "color": "green", "updates": True, "age": 30},
                  errors={"display_name": ["<invalid>"]}, submit_label="Save & continue")
    assert 'data-wh-widget="form"' in markup and 'method="post"' in markup
    assert 'aria-required="true"' in markup and 'maxlength="24"' in markup
    assert 'placeholder="Try &quot;Ada&quot;"' in markup
    assert "Display &lt;name&gt;" in markup
    assert "&lt;img src=x onerror=&quot;boom&quot;&gt;" in markup
    assert "&lt;script&gt;bad&lt;/script&gt;" in markup
    assert '<option value="green" selected>green</option>' in markup
    assert 'type="checkbox" value="true" checked' in markup
    assert 'aria-invalid="true"' in markup and "&lt;invalid&gt;" in markup
    assert "Save &amp; continue" in markup
    assert " onerror=\"boom\"" not in markup

    with pytest.raises(FormError, match="same-site"):
        form(fields, action="javascript:alert(1)")
    with pytest.raises(FormError, match="unique"):
        form([FormField("x"), FormField("x")])
    with pytest.raises(FormError, match="select fields"):
        FormField("choice", type="select")


def test_toast_has_live_region_dismissal_and_validated_duration() -> None:
    markup = toast("Saved <draft>", kind="success", duration_ms=2500, toast_id="save-toast")
    assert 'role="status"' in markup and 'aria-live="polite"' in markup
    assert 'data-duration-ms="2500"' in markup and "Saved &lt;draft&gt;" in markup
    assert "Dismiss notification" in markup and "setTimeout" in markup
    error = toast("Could not save", kind="error", dismissible=False)
    assert 'role="alert"' in error and 'aria-live="assertive"' in error
    assert "wh-toast-close" not in error
    for kwargs in ({"kind": "fatal"}, {"duration_ms": 60_001}, {"toast_id": "bad id"}):
        with pytest.raises(FormError):
            toast("Message", **kwargs)


def test_module_can_be_imported_from_whisper_runtime() -> None:
    source = '''pyimport whisper_lang.web as web
print(web.toast("Ready", kind="info").find("Ready") >= 0)
'''
    _, printed, _ = run_whisper_program(source, call_main=False, capture_stdout=True)
    assert printed == ["True"]


def main() -> None:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider"])
    if result != 0:
        raise SystemExit(int(result))
    print(PASS_TOKEN)


if __name__ == "__main__":
    main()
