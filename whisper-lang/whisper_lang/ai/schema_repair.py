"""WHISP-360: AI output safety & schema-repair middleware.

Pipeline for untrusted model output, in three composable stages:

1. **Safety screen** (:func:`safety_screen`) - strips control
   characters, redacts secret-shaped substrings (``sk-...``, AWS keys,
   ``password=...`` assignments), and flags prompt-injection phrases
   ("ignore previous instructions", role-override text, ...).
2. **JSON extraction & repair** (:func:`extract_json`,
   :func:`repair_json`) - pulls the JSON payload out of prose/fences
   and fixes the classic LLM JSON faults: trailing commas, single
   quotes, ``True``/``False``/``None``, ``//`` and ``/* */`` comments,
   smart quotes, and unquoted keys.
3. **Schema coercion** (:func:`coerce_to_schema`) - safe type
   coercions (numeric/boolean strings, int->float) applied before
   re-validating with the shared ``std.validate`` rules, so a model
   that emits ``{"age": "30"}`` for an int field still validates.

``process_ai_output(text, schema=...)`` runs the full pipeline and
returns ``Result[ProcessedOutput]`` (shared stdlib Result type) with
the value, whether repair was needed, and every safety flag raised.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from whisper_lang.stdlib.fs import Err, FsError, Ok
from whisper_lang.stdlib.validate_lib import _coerce_rule, validate

__all__ = [
    "ProcessedOutput", "safety_screen", "extract_json", "repair_json",
    "coerce_to_schema", "process_ai_output", "INJECTION_PHRASES",
]

INJECTION_PHRASES = (
    "ignore previous instructions",
    "ignore all previous",
    "disregard previous",
    "forget your instructions",
    "you are now",
    "system prompt",
    "developer message",
    "override instructions",
    "reveal your instructions",
    "jailbreak",
)

_SECRET_PATTERNS = (
    (re.compile(r"sk-[A-Za-z0-9_\-]{8,}"), "api-key"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "aws-key"),
    (re.compile(r"(?i)\b(password|passwd|api[_-]?key|access[_-]?token|secret)\b"
                r"\s*[:=]\s*\S+"), "credential"),
)


@dataclass(frozen=True)
class ProcessedOutput:
    value: Any
    repaired: bool = False
    flags: tuple = ()
    screened_text: str = ""


# --------------------------------------------------------------------------
# 1) safety screen
# --------------------------------------------------------------------------
def safety_screen(text: str):
    """Return ``(cleaned_text, flags_tuple)``.

    Control characters (except tab/newline) are stripped, secret-shaped
    substrings are replaced with ``***``, and injection phrases are
    flagged (text kept, caller decides policy).
    """
    if not isinstance(text, str):
        text = str(text)
    flags: list = []
    cleaned = "".join(ch for ch in text if ch in ("\t", "\n") or ord(ch) >= 0x20)
    if len(cleaned) != len(text):
        flags.append("control-chars-stripped")
    lowered = cleaned.lower()
    for phrase in INJECTION_PHRASES:
        if phrase in lowered:
            flags.append(f"injection:{phrase}")
    for pattern, label in _SECRET_PATTERNS:
        cleaned2, n = pattern.subn("***", cleaned)
        if n:
            flags.append(f"secret-redacted:{label}")
            cleaned = cleaned2
    return cleaned, tuple(flags)


# --------------------------------------------------------------------------
# 2) JSON extraction & repair
# --------------------------------------------------------------------------
def _balanced_extract(text: str) -> Optional[str]:
    """First balanced {...} or [...] substring, string-aware."""
    starts = [(text.find("{"), "{"), (text.find("["), "[")]
    starts = [(i, c) for i, c in starts if i >= 0]
    if not starts:
        return None
    start, opener = min(starts)
    closer = "}" if opener == "{" else "]"
    depth = 0
    in_str: Optional[str] = None
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ("\"", "'"):
            in_str = ch
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def extract_json(text: str):
    """``Ok(value)`` for the JSON payload inside arbitrary model text,
    or ``Err(FsError('EEXTRACT', ...))`` when none is found/parses."""
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    candidate = fence.group(1) if fence else _balanced_extract(text)
    if candidate is None:
        return Err(FsError("EEXTRACT", "no JSON object/array found in output"))
    try:
        return Ok(json.loads(candidate))
    except json.JSONDecodeError as exc:
        return Err(FsError("EEXTRACT", f"extracted text is not valid JSON: {exc}"))


_SMART = {"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'",
          "\u00ab": '"', "\u00bb": '"'}


def _scan_fix(text: str) -> str:
    """Char scanner: smart quotes -> straight, // and /* */ comments
    removed, single-quoted strings -> double-quoted, True/False/None
    -> true/false/null. String contents (double-quoted) untouched."""
    out: list = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in _SMART:
            ch = _SMART[ch]
        if ch == '"':
            # copy double-quoted string verbatim (smart quotes normalized)
            j = i + 1
            buf = [ch]
            while j < n:
                raw = text[j]
                c = _SMART.get(raw, raw)
                buf.append(c)
                if raw == "\\" and j + 1 < n:
                    buf.append(text[j + 1])
                    j += 2
                    continue
                j += 1
                if c == '"':
                    break
            out.append("".join(buf))
            i = j
            continue
        if ch == "'":
            # single-quoted string -> double-quoted, escaping inner "
            j = i + 1
            buf = ['"']
            closed = False
            while j < n:
                c = text[j]
                if c == "\\" and j + 1 < n:
                    nxt = text[j + 1]
                    buf.append(nxt if nxt == "'" else "\\" + nxt)
                    j += 2
                    continue
                if c == "'":
                    closed = True
                    j += 1
                    break
                if c == '"':
                    buf.append('\\"')
                else:
                    buf.append(c)
                j += 1
            if closed:
                buf.append('"')
                out.append("".join(buf))
                i = j
                continue
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            word = text[i:j]
            out.append({"True": "true", "False": "false", "None": "null"}.get(word, word))
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _quote_bare_keys(text: str) -> str:
    return re.sub(r'([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:',
                  r'\1"\2":', text)


def _strip_trailing_commas(text: str) -> str:
    out: list = []
    i, n = 0, len(text)
    in_str = False
    escaped = False
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "]}":
                i += 1
                continue  # drop trailing comma
        out.append(ch)
        i += 1
    return "".join(out)


def repair_json(text: str):
    """``Ok((value, repaired_bool))``: parse, repairing common faults
    if the first parse fails. ``Err(FsError('EREPAIR', ...))`` if the
    text is unrepairable."""
    candidates = []
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        candidates.append(fence.group(1))
    balanced = _balanced_extract(text)
    if balanced is not None and balanced not in candidates:
        candidates.append(balanced)
    candidates.append(text)
    for cand in candidates:
        try:
            return Ok((json.loads(cand), False))
        except json.JSONDecodeError:
            pass
    for cand in candidates:
        fixed = _strip_trailing_commas(_quote_bare_keys(_scan_fix(cand)))
        try:
            value = json.loads(fixed)
        except json.JSONDecodeError:
            continue
        # second pass (idempotent guard): re-serialize must parse clean
        json.loads(json.dumps(value))
        return Ok((value, True))
    return Err(FsError("EREPAIR", "output is not repairable JSON"))


# --------------------------------------------------------------------------
# 3) schema coercion + validation
# --------------------------------------------------------------------------
def _coerce_value(value: Any, raw_rule) -> Any:
    rule = _coerce_rule(raw_rule, "<field>")
    if rule.fields is not None and isinstance(value, dict):
        return {k: _coerce_value(v, rule.fields[k]) if k in rule.fields else v
                for k, v in value.items()}
    if rule.items is not None and isinstance(value, list):
        return [_coerce_value(v, rule.items) for v in value]
    if rule.type == "int" and isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return value
    if rule.type == "float" and isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return value
    if rule.type == "bool" and isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "yes", "1"):
            return True
        if low in ("false", "no", "0"):
            return False
    if rule.type == "int" and isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def coerce_to_schema(data: Any, schema: dict, unknown: str = "ignore"):
    """Safe-coerce strings/numbers to schema types, then validate with
    std.validate. Returns ``Ok(cleaned)`` / ``Err(ValidationError)``."""
    if isinstance(data, dict):
        coerced = {k: _coerce_value(v, schema[k]) if k in schema else v
                   for k, v in data.items()}
    else:
        coerced = data
    return validate(coerced, schema, unknown=unknown)


# --------------------------------------------------------------------------
# full pipeline
# --------------------------------------------------------------------------
def process_ai_output(text: str, schema: Optional[dict] = None,
                      expect_json: bool = False, unknown: str = "ignore"):
    """Screen -> (extract/repair JSON) -> (coerce+validate).

    Returns ``Ok(ProcessedOutput)`` or ``Err``. With ``schema`` the
    value is the validated cleaned dict; with ``expect_json`` and no
    schema it is the parsed JSON value; otherwise the screened text.
    """
    cleaned, flags = safety_screen(text)
    if schema is None and not expect_json:
        return Ok(ProcessedOutput(cleaned, False, flags, cleaned))
    repaired_result = repair_json(cleaned)
    if repaired_result.is_err():
        return repaired_result
    value, repaired = repaired_result.value
    flags = flags + (("json-repaired",) if repaired else ())
    if schema is not None:
        if not isinstance(value, dict):
            return Err(FsError("ETYPE",
                               f"expected JSON object for schema, got {type(value).__name__}"))
        validated = coerce_to_schema(value, schema, unknown=unknown)
        if validated.is_err():
            return validated
        value = validated.value
    return Ok(ProcessedOutput(value, repaired, flags, cleaned))
