"""Accessible form validation and toast markup for server-rendered Whisper apps.

``form`` renders HTML5 constraints and preserves escaped submitted values;
``validate_form`` repeats those constraints on the server and returns typed
values plus field errors. ``toast`` produces a live-region notification with a
safe severity and bounded lifetime. All user-provided content is escaped.
"""

from __future__ import annotations

import html
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

__all__ = [
    "PASS_TOKEN", "FormError", "FormField", "ValidationResult", "Toast",
    "validate_form", "form", "toast",
]

PASS_TOKEN = "WHISP-483 PASS"
_IDENTIFIER = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,127}$")
_INTEGER = re.compile(r"^-?(?:0|[1-9][0-9]*)$")
_EMAIL = re.compile(r"^[^\s@<>]+@[^\s@<>]+\.[^\s@<>.]+$")
_FIELD_TYPES = {"text", "email", "password", "search", "url", "tel", "number", "integer", "textarea", "checkbox", "select"}
_TOAST_KINDS = {"info", "success", "warning", "error"}


class FormError(ValueError):
    """Invalid form schema or rendering option."""


@dataclass(frozen=True)
class FormField:
    name: str
    label: str | None = None
    type: str = "text"
    required: bool = False
    placeholder: str = ""
    choices: tuple[str, ...] = ()
    pattern: str | None = None
    min_length: int | None = None
    max_length: int | None = None
    minimum: float | None = None
    maximum: float | None = None
    validator: Callable[[Any], str | None] | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _IDENTIFIER.fullmatch(self.name):
            raise FormError(f"invalid field name: {self.name!r}")
        if not isinstance(self.type, str) or self.type not in _FIELD_TYPES:
            raise FormError(f"unsupported field type: {self.type!r}")
        if self.label is not None and not isinstance(self.label, str):
            raise FormError("label must be text")
        if not isinstance(self.placeholder, str):
            raise FormError("placeholder must be text")
        if not isinstance(self.choices, (list, tuple)):
            raise FormError("choices must be a sequence of strings")
        if not isinstance(self.required, bool):
            raise FormError("required must be bool")
        if self.type == "select" and not self.choices:
            raise FormError("select fields require at least one choice")
        if any(not isinstance(item, str) for item in self.choices):
            raise FormError("select choices must be unique strings")
        if len(set(self.choices)) != len(self.choices):
            raise FormError("select choices must be unique strings")
        if self.type != "select" and self.choices:
            raise FormError("choices are only valid for select fields")
        if self.pattern is not None:
            if not isinstance(self.pattern, str) or len(self.pattern) > 512:
                raise FormError("pattern must be text up to 512 characters")
            try:
                re.compile(self.pattern)
            except re.error as exc:
                raise FormError(f"invalid field pattern: {exc}") from exc
        for option, value in (("min_length", self.min_length), ("max_length", self.max_length)):
            if value is not None and (type(value) is not int or value < 0):
                raise FormError(f"{option} must be a non-negative integer")
        if self.min_length is not None and self.max_length is not None and self.min_length > self.max_length:
            raise FormError("min_length cannot exceed max_length")
        if self.type not in ("text", "email", "password", "search", "url", "tel", "textarea") and (self.min_length is not None or self.max_length is not None or self.pattern is not None):
            raise FormError("length and pattern constraints require a text field")
        for option, value in (("minimum", self.minimum), ("maximum", self.maximum)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
                raise FormError(f"{option} must be a finite number")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise FormError("minimum cannot exceed maximum")
        if self.type not in ("number", "integer") and (self.minimum is not None or self.maximum is not None):
            raise FormError("minimum and maximum require a number or integer field")
        if self.validator is not None and not callable(self.validator):
            raise FormError("validator must be callable")

    @property
    def display_label(self) -> str:
        return self.label if self.label is not None else self.name.replace("_", " ").title()


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    values: Mapping[str, Any]
    errors: Mapping[str, tuple[str, ...]]

    def field_errors(self, name: str) -> tuple[str, ...]:
        return self.errors.get(name, ())

    def as_dict(self) -> dict[str, Any]:
        return {"valid": self.valid, "values": dict(self.values),
                "errors": {name: list(messages) for name, messages in self.errors.items()}}


@dataclass(frozen=True)
class Toast:
    message: str
    kind: str = "info"
    duration_ms: int = 4000
    toast_id: str = "wh-toast"

    def render_html(self) -> str:
        return toast(self.message, kind=self.kind, duration_ms=self.duration_ms, toast_id=self.toast_id)


def _fields(fields: Sequence[FormField]) -> tuple[FormField, ...]:
    if not isinstance(fields, (list, tuple)) or any(not isinstance(item, FormField) for item in fields):
        raise FormError("fields must be a sequence of FormField values")
    names = [item.name for item in fields]
    if len(set(names)) != len(names):
        raise FormError("field names must be unique")
    return tuple(fields)


def _value_for(field: FormField, raw: Any, errors: list[str]) -> Any:
    if field.type == "checkbox":
        if raw in (None, "", False, 0, "0", "false", "off"):
            value = False
        elif raw in (True, 1, "1", "true", "on"):
            value = True
        else:
            errors.append("must be a checkbox value")
            return False
        if field.required and not value:
            errors.append("must be checked")
        return value

    if raw is None:
        raw = ""
    if not isinstance(raw, str):
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            raw = str(raw)
        else:
            errors.append("must be text")
            return ""
    value = raw.strip() if field.type in ("email", "url", "number", "integer", "select") else raw
    if not value:
        if field.required:
            errors.append("is required")
        return value
    if field.type == "email" and not _EMAIL.fullmatch(value):
        errors.append("must be a valid email address")
    elif field.type == "url" and not re.match(r"^https?://[^\s/]+(?:/[^\s]*)?$", value, re.IGNORECASE):
        errors.append("must be an http or https URL")
    elif field.type == "integer":
        if not _INTEGER.fullmatch(value):
            errors.append("must be a whole number")
        else:
            value = int(value)
    elif field.type == "number":
        try:
            value = float(value)
            if not math.isfinite(value):
                raise ValueError("not finite")
        except ValueError:
            value = raw
            errors.append("must be a finite number")
    elif field.type == "select" and value not in field.choices:
        errors.append("must be one of the listed choices")

    if isinstance(value, str):
        if field.min_length is not None and len(value) < field.min_length:
            errors.append(f"must be at least {field.min_length} characters")
        if field.max_length is not None and len(value) > field.max_length:
            errors.append(f"must be at most {field.max_length} characters")
        if field.pattern is not None and value and re.fullmatch(field.pattern, value) is None:
            errors.append("does not match the required format")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if field.minimum is not None and value < field.minimum:
            errors.append(f"must be at least {field.minimum:g}")
        if field.maximum is not None and value > field.maximum:
            errors.append(f"must be at most {field.maximum:g}")
    if field.validator is not None:
        try:
            message = field.validator(value)
        except Exception as exc:
            errors.append(f"could not be validated: {type(exc).__name__}")
        else:
            if message is not None:
                if not isinstance(message, str):
                    raise FormError("custom validator must return a string or None")
                if message:
                    errors.append(message)
    return value


def validate_form(fields: Sequence[FormField], data: Mapping[str, Any]) -> ValidationResult:
    """Validate submitted values and convert number/integer/checkbox types."""
    schema = _fields(fields)
    if not isinstance(data, Mapping):
        raise FormError("form data must be a mapping")
    known = {item.name for item in schema}
    errors: dict[str, tuple[str, ...]] = {}
    unknown = sorted(str(key) for key in data if key not in known)
    if unknown:
        errors["_form"] = ("unknown field(s): " + ", ".join(unknown),)
    values: dict[str, Any] = {}
    for item in schema:
        messages: list[str] = []
        values[item.name] = _value_for(item, data.get(item.name), messages)
        if messages:
            errors[item.name] = tuple(messages)
    return ValidationResult(not errors, values, errors)


def _attributes(field: FormField, widget_id: str) -> str:
    attrs = [f'id="{html.escape(widget_id, quote=True)}"',
             f'name="{html.escape(field.name, quote=True)}"']
    if field.required:
        attrs.append("required")
        attrs.append('aria-required="true"')
    if field.placeholder:
        attrs.append(f'placeholder="{html.escape(field.placeholder, quote=True)}"')
    if field.min_length is not None:
        attrs.append(f'minlength="{field.min_length}"')
    if field.max_length is not None:
        attrs.append(f'maxlength="{field.max_length}"')
    if field.pattern is not None and field.type != "textarea":
        attrs.append(f'pattern="{html.escape(field.pattern, quote=True)}"')
    if field.minimum is not None and field.type in ("number", "integer"):
        attrs.append(f'min="{field.minimum:g}"')
    if field.maximum is not None and field.type in ("number", "integer"):
        attrs.append(f'max="{field.maximum:g}"')
    return " ".join(attrs)


def form(
    fields: Sequence[FormField],
    *,
    form_id: str = "wh-form",
    action: str = "#",
    method: str = "post",
    values: Mapping[str, Any] | None = None,
    errors: Mapping[str, str | Sequence[str]] | None = None,
    submit_label: str = "Submit",
) -> str:
    """Render an accessible form with browser constraints and inline errors."""
    schema = _fields(fields)
    if not isinstance(form_id, str) or not _IDENTIFIER.fullmatch(form_id):
        raise FormError("invalid form_id")
    if not isinstance(action, str) or not action.startswith(("/", "#")) or action.startswith("//") or any(ord(c) < 32 for c in action):
        raise FormError("action must be a same-site path or fragment")
    method = method.lower() if isinstance(method, str) else ""
    if method not in ("get", "post"):
        raise FormError("method must be get or post")
    if not isinstance(submit_label, str) or not submit_label:
        raise FormError("submit_label must be non-empty text")
    values = values or {}
    errors = errors or {}
    if not isinstance(values, Mapping) or not isinstance(errors, Mapping):
        raise FormError("values and errors must be mappings")
    parts = [f'<form id="{html.escape(form_id, quote=True)}" action="{html.escape(action, quote=True)}" method="{method}" data-wh-widget="form">']
    form_errors = errors.get("_form", ())
    if isinstance(form_errors, str):
        form_errors = (form_errors,) if form_errors else ()
    if not isinstance(form_errors, (list, tuple)):
        raise FormError("form errors must be text or a sequence of text")
    if form_errors:
        parts.append('<ul class="wh-form-errors" role="alert">' + "".join(
            f"<li>{html.escape(str(message))}</li>" for message in form_errors
        ) + "</ul>")
    for item in schema:
        field_id = f"{form_id}-{item.name}"
        label = html.escape(item.display_label)
        attr = _attributes(item, field_id)
        raw_value = values.get(item.name, "")
        if item.type == "checkbox":
            checked = " checked" if raw_value in (True, "true", "on", 1) else ""
            control = f'<input {attr} type="checkbox" value="true"{checked}>'
        elif item.type == "select":
            choices = []
            for option in item.choices:
                selected = " selected" if str(raw_value) == option else ""
                escaped = html.escape(option, quote=True)
                choices.append(f'<option value="{escaped}"{selected}>{html.escape(option)}</option>')
            control = f'<select {attr}>{"".join(choices)}</select>'
        elif item.type == "textarea":
            control = f'<textarea {attr}>{html.escape(str(raw_value))}</textarea>'
        else:
            input_type = "number" if item.type in ("number", "integer") else item.type
            control = f'<input {attr} type="{input_type}" value="{html.escape(str(raw_value), quote=True)}">'
        field_errors = errors.get(item.name, ())
        if isinstance(field_errors, str):
            field_errors = (field_errors,) if field_errors else ()
        if not isinstance(field_errors, (list, tuple)):
            raise FormError(f"errors for {item.name!r} must be text or a sequence of text")
        error_html = "".join(f"<li>{html.escape(str(message))}</li>" for message in field_errors)
        described = f' aria-describedby="{field_id}-errors"' if error_html else ""
        if described:
            control = control.replace(">", described + ">", 1)
            control = control.replace("<input ", '<input aria-invalid="true" ', 1) if "<input " in control else control
            control = control.replace("<select ", '<select aria-invalid="true" ', 1) if "<select " in control else control
            control = control.replace("<textarea ", '<textarea aria-invalid="true" ', 1) if "<textarea " in control else control
        parts.append(f'<div class="wh-form-field" data-field="{html.escape(item.name, quote=True)}">')
        if item.type == "checkbox":
            parts.append(f'<label for="{field_id}">{control} {label}</label>')
        else:
            parts.append(f'<label for="{field_id}">{label}{" <span aria-hidden=\"true\">*</span>" if item.required else ""}</label>{control}')
        if error_html:
            parts.append(f'<ul id="{field_id}-errors" class="wh-form-errors" role="alert">{error_html}</ul>')
        parts.append("</div>")
    parts.append(f'<button type="submit">{html.escape(submit_label)}</button></form>')
    return "".join(parts)


def toast(message: str, *, kind: str = "info", duration_ms: int = 4000,
          toast_id: str = "wh-toast", dismissible: bool = True) -> str:
    """Render a live-region toast with a validated severity and dismissal affordance."""
    if not isinstance(message, str) or not message.strip():
        raise FormError("toast message must be non-empty text")
    if not isinstance(kind, str) or kind not in _TOAST_KINDS:
        raise FormError(f"kind must be one of {', '.join(sorted(_TOAST_KINDS))}")
    if type(duration_ms) is not int or not 0 <= duration_ms <= 60_000:
        raise FormError("duration_ms must be an integer from 0 to 60000")
    if not isinstance(toast_id, str) or not _IDENTIFIER.fullmatch(toast_id):
        raise FormError("invalid toast_id")
    if not isinstance(dismissible, bool):
        raise FormError("dismissible must be bool")
    role = "alert" if kind == "error" else "status"
    close = f'<button type="button" class="wh-toast-close" aria-label="Dismiss notification" data-wh-dismiss="{html.escape(toast_id, quote=True)}">×</button>' if dismissible else ""
    markup = (
        f'<div id="{html.escape(toast_id, quote=True)}" class="wh-toast wh-toast-{kind}" '
        f'role="{role}" aria-live="{"assertive" if role == "alert" else "polite"}" '
        f'data-wh-widget="toast" data-duration-ms="{duration_ms}">'
        f'<span class="wh-toast-message">{html.escape(message)}</span>{close}</div>'
    )
    behavior = (
        "<script>(function(){var t=document.currentScript.previousElementSibling;"
        "if(!t)return;var b=t.querySelector('[data-wh-dismiss]');"
        "if(b)b.addEventListener('click',function(){t.remove()});"
        "var d=Number(t.dataset.durationMs);if(d>0)window.setTimeout(function(){t.remove()},d)"
        "})();</script>"
    )
    return markup + behavior


def main() -> int:
    fields = [FormField("email", type="email", required=True),
              FormField("age", type="integer", minimum=13)]
    result = validate_form(fields, {"email": "ada@example.com", "age": "37"})
    assert result.valid and result.values["age"] == 37
    print(form(fields, form_id="signup", values={"email": "ada@example.com"}))
    print(toast("Form saved", kind="success"))
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
