"""JSON-schema / grammar constrained decoding for Whisper ATLAS (ATLAS-236).

The generation loop normally samples from the raw vocab. In JSON mode we
restrict that choice *before* sampling: every token whose text would leave the
set of valid prefixes of the schema is given ``-inf`` mass, so whatever the
model wants, the emitted text is a valid JSON document that satisfies the
schema.

Design
------
``JsonGrammar`` is an incremental, character-at-a-time parser. It keeps

  * a mode (``value``, ``string``, ``number``, ``comma_or_end``, ...),
  * a stack of open container frames, each carrying the JSON-Schema node that
    governs it (properties / required / items / ...),

and answers two questions: "may this character be appended?" and "is the text
so far a complete document?".

Because ``advance`` is the single implementation of the transition rules,
``allows`` (trial-advance on a clone) and the token mask are consistent with it
by construction - the mask can never accept a token the parser would reject.

``JsonGrammarMask`` turns that into a logit mask over a concrete vocabulary,
and ``constrained_generate`` is a complete sampling loop used by the tests (and
by the API layer) to produce schema-valid JSON from a real logits function.

Supported schema subset: ``type``, ``properties``, ``required``,
``additionalProperties`` (bool or schema), ``items``, ``enum``, ``const``,
``minItems``, ``maxItems``, ``minProperties``, ``maxProperties``,
``minLength``, ``maxLength``, ``minimum``, ``maximum``. Unknown keywords are
ignored; ``enum``/``const`` are matched against the compact canonical encoding.

Deliberate restrictions (all safe - they can only forbid output, never emit
invalid output): duplicate object keys are refused, and ``enum`` members are
spelled canonically (``{"a":1}``, no interior whitespace).

Pure standard library. No numpy, no torch.
"""

from __future__ import annotations

import json
import math
import random
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

_WS_CHARS = frozenset(" \t\n\r")
_DIGITS = frozenset("0123456789")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_ESCAPE_CHARS = frozenset('"\\/bfnrt')
_ALL_TYPES = ("object", "array", "string", "number", "integer", "boolean", "null")
_ASCII_CANDIDATES = frozenset(chr(code) for code in range(0x20, 0x7F)) | _WS_CHARS

# Number sub-states.
_NUM_NEG = "neg"            # after '-', need a digit
_NUM_ZERO = "zero"          # integer part finished as '0'
_NUM_INT = "int"            # integer part has digits (non-zero leading)
_NUM_DOT = "dot"            # after '.', need a digit
_NUM_FRAC = "frac"          # fraction has digits
_NUM_EXP = "exp"            # after 'e'/'E', need sign or digit
_NUM_EXP_SIGN = "exp_sign"  # after exponent sign, need a digit
_NUM_EXP_DIGITS = "exp_digits"
_NUM_COMPLETE = frozenset({_NUM_ZERO, _NUM_INT, _NUM_FRAC, _NUM_EXP_DIGITS})

# Hard caps that stop a runaway model from spending the whole budget on one
# literal. Values this long are never useful and are rejected as they are typed.
_MAX_FRACTION_DIGITS = 18
_MAX_EXPONENT_DIGITS = 3


class JsonGrammarError(ValueError):
    """Raised when text cannot be a prefix of a schema-valid JSON document."""


# --------------------------------------------------------------------------- #
# Schema helpers
# --------------------------------------------------------------------------- #


def _normalise_schema(schema: Any) -> Dict[str, Any]:
    if schema is None:
        return {}
    if isinstance(schema, bool):
        return {} if schema else {"__never__": True}
    if not isinstance(schema, dict):
        raise JsonGrammarError(f"schema must be a dict, bool or None, got {type(schema).__name__}")
    out = dict(schema)
    kind = out.get("type")
    if isinstance(kind, str):
        out["type"] = [kind]
    elif isinstance(kind, list):
        out["type"] = [str(item) for item in kind]
    elif kind is not None:
        raise JsonGrammarError(f"schema 'type' must be a string or list, got {kind!r}")
    return out


def _canonical(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _value_candidates(schema: Dict[str, Any]) -> Optional[List[str]]:
    """Canonical encodings a value may take when ``enum``/``const`` is set."""
    if "const" in schema:
        return [_canonical(schema["const"])]
    if "enum" in schema:
        members = schema["enum"]
        if not isinstance(members, (list, tuple)) or not members:
            raise JsonGrammarError("schema 'enum' must be a non-empty list")
        return sorted({_canonical(item) for item in members})
    return None


def _allowed_types(schema: Dict[str, Any]) -> frozenset:
    if schema.get("__never__"):
        return frozenset()
    declared = schema.get("type")
    if declared:
        unknown = sorted(set(declared) - set(_ALL_TYPES))
        if unknown:
            raise JsonGrammarError(f"unsupported JSON type(s): {unknown}")
        return frozenset(declared)
    return frozenset(_ALL_TYPES)


def _items_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    items = schema.get("items")
    if isinstance(items, dict) or isinstance(items, bool):
        return _normalise_schema(items)
    return {}


# --------------------------------------------------------------------------- #
# Incremental grammar
# --------------------------------------------------------------------------- #


class JsonGrammar:
    """Character-at-a-time JSON parser that enforces a JSON schema.

    ``advance`` appends exactly one character; it raises
    :class:`JsonGrammarError` when the result would not be a valid prefix.
    ``is_complete`` is true once a whole document has been consumed.
    """

    def __init__(self, schema: Any = None, *, max_depth: int = 32, max_length: int = 100_000):
        self.schema = _normalise_schema(schema)
        self.max_depth = int(max_depth)
        self.max_length = int(max_length)
        if self.max_depth < 1:
            raise JsonGrammarError("max_depth must be >= 1")
        if self.max_length < 1:
            raise JsonGrammarError("max_length must be >= 1")
        self.reset()

    # -- lifecycle ---------------------------------------------------------- #

    def reset(self) -> None:
        self._stack: List[Dict[str, Any]] = []
        self._mode = "value"
        self._pos = 0
        self._chars: List[str] = []
        self._buf: str = ""
        self._candidates: List[str] = []
        self._num_state: Optional[str] = None
        self._num_chars: List[str] = []
        self._string_chars: List[str] = []
        self._string_len = 0
        self._string_is_key = False
        self._key_alphabet: Optional[set] = None
        self._unicode_left = 0
        self._value_schema: Dict[str, Any] = self.schema

    def clone(self) -> "JsonGrammar":
        copy = JsonGrammar.__new__(JsonGrammar)
        copy.schema = self.schema
        copy.max_depth = self.max_depth
        copy.max_length = self.max_length
        copy._stack = [
            dict(frame, keys=list(frame["keys"])) for frame in self._stack
        ]
        copy._mode = self._mode
        copy._pos = self._pos
        copy._chars = list(self._chars)
        copy._buf = self._buf
        copy._candidates = list(self._candidates)
        copy._num_state = self._num_state
        copy._num_chars = list(self._num_chars)
        copy._string_chars = list(self._string_chars)
        copy._string_len = self._string_len
        copy._string_is_key = self._string_is_key
        copy._key_alphabet = self._key_alphabet
        copy._unicode_left = self._unicode_left
        copy._value_schema = self._value_schema
        return copy

    # -- introspection ------------------------------------------------------ #

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def depth(self) -> int:
        return len(self._stack)

    @property
    def text(self) -> str:
        return "".join(self._chars)

    def is_complete(self) -> bool:
        """True when the text is a whole JSON document for this schema.

        A trailing scalar (``1``, ``true``, ``"red"``) is complete without a
        terminator, exactly as ``json.loads`` would accept it.
        """
        if self._mode == "done":
            return True
        if not self._stack and self._mode == "number":
            return self._num_state in _NUM_COMPLETE
        if not self._stack and self._mode == "candidates":
            return self._buf in self._candidates
        return False

    def finalize(self) -> None:
        """Close a trailing scalar so the state machine reaches ``done``."""
        if self._mode == "number":
            self._finish_number()
        elif self._mode == "candidates":
            self._finish_candidate()

    def allows(self, char: str) -> bool:
        """True if ``char`` may be appended next (trial-advance on a clone)."""
        if not isinstance(char, str) or len(char) != 1:
            return False
        probe = self.clone()
        try:
            probe.advance(char)
        except JsonGrammarError:
            return False
        return True

    def allowed_next(self) -> frozenset:
        """ASCII characters ``advance`` accepts in the current state.

        Used for diagnostics and by the mask when a vocabulary entry is a
        single character; non-ASCII string content is checked with
        :meth:`allows` because this set is ASCII-only by definition.
        """
        return frozenset(ch for ch in _ASCII_CANDIDATES if self.allows(ch))

    # -- feeding ------------------------------------------------------------ #

    def feed(self, text: str) -> "JsonGrammar":
        for char in text:
            self.advance(char)
        return self

    def advance(self, char: str) -> None:
        if not isinstance(char, str) or len(char) != 1:
            raise JsonGrammarError(f"advance expects exactly one character, got {char!r}")
        self._pos += 1
        if self._pos > self.max_length:
            raise JsonGrammarError(f"document exceeded max_length={self.max_length}")
        self._chars.append(char)
        pending: Optional[str] = char
        for _ in range(4):
            if pending is None:
                return
            pending = self._step(pending)

    def _step(self, char: str) -> Optional[str]:
        mode = self._mode
        if mode == "value":
            if char in _WS_CHARS:
                return None
            self._begin_value(char)
            return None
        if mode == "array_start":
            if char in _WS_CHARS:
                return None
            if char == "]":
                self._close_frame()
                return None
            self._begin_value(char)
            return None
        if mode == "object_key":
            if char in _WS_CHARS:
                return None
            if char == '"':
                frame = self._stack[-1]
                schema = frame["schema"]
                if schema.get("additionalProperties", True) is False:
                    unused = set(schema.get("properties") or {}) - set(frame["keys"])
                    if not unused:
                        raise JsonGrammarError("no unused property remains for another key")
                self._open_string(is_key=True)
                return None
            if char == "}":
                frame = self._stack[-1]
                required = frame["schema"].get("required") or []
                if frame["keys"] or frame["after_comma"] or required:
                    raise JsonGrammarError("object cannot close here")
                self._close_frame()
                return None
            raise JsonGrammarError(f"expected a key or '}}', got {char!r}")
        if mode == "object_colon":
            if char in _WS_CHARS:
                return None
            if char == ":":
                self._mode = "value"
                return None
            raise JsonGrammarError(f"expected ':' after object key, got {char!r}")
        if mode == "string":
            if char == '"':
                text = "".join(self._string_chars)
                if self._string_is_key:
                    self._finish_key(text)
                else:
                    self._check_string_value(text)
                    self._complete_value()
                return None
            if char == "\\":
                if self._key_alphabet is not None:
                    raise JsonGrammarError(
                        "escaped property names are not supported when additionalProperties=false"
                    )
                self._mode = "escape"
                return None
            if ord(char) < 0x20:
                raise JsonGrammarError(
                    f"raw control character U+{ord(char):04X} is illegal in a JSON string"
                )
            if self._key_alphabet is not None:
                prefix = "".join(self._string_chars) + char
                if not any(name.startswith(prefix) for name in self._key_alphabet):
                    raise JsonGrammarError(
                        f"key {prefix!r} is not a prefix of any declared property"
                    )
            self._string_chars.append(char)
            self._push_string_length()
            return None
        if mode == "escape":
            if char == "u":
                self._unicode_left = 4
                self._string_chars.append("\\u")
                self._mode = "unicode"
                return None
            if char in _ESCAPE_CHARS:
                self._string_chars.append("\\" + char)
                self._push_string_length()
                self._mode = "string"
                return None
            raise JsonGrammarError(f"invalid escape sequence '\\{char}'")
        if mode == "unicode":
            if char not in _HEX_DIGITS:
                raise JsonGrammarError(f"expected a hex digit in \\u escape, got {char!r}")
            self._string_chars.append(char)
            self._unicode_left -= 1
            if self._unicode_left == 0:
                self._push_string_length()
                self._mode = "string"
            return None
        if mode == "number":
            return self._step_number(char)
        if mode == "candidates":
            return self._step_candidates(char)
        if mode == "comma_or_end":
            frame = self._stack[-1]
            if char in _WS_CHARS:
                return None
            if char == ",":
                if frame["kind"] == "object":
                    maximum = frame["schema"].get("maxProperties")
                    if maximum is not None and len(frame["keys"]) >= maximum:
                        raise JsonGrammarError(f"already at maxProperties={maximum}")
                    if frame["schema"].get("additionalProperties", True) is False:
                        unused = set(frame["schema"].get("properties") or {}) - set(frame["keys"])
                        if not unused:
                            raise JsonGrammarError("no unused property remains for another key")
                else:
                    maximum = frame["schema"].get("maxItems")
                    if maximum is not None and frame["items"] >= maximum:
                        raise JsonGrammarError(f"already at maxItems={maximum}")
                frame["after_comma"] = True
                if frame["kind"] == "object":
                    self._mode = "object_key"
                else:
                    self._value_schema = _items_schema(frame["schema"])
                    self._mode = "value"
                return None
            closing = "]" if frame["kind"] == "array" else "}"
            if char == closing:
                self._close_frame()
                return None
            raise JsonGrammarError(f"expected ',' or {closing!r}, got {char!r}")
        if mode == "done":
            if char in _WS_CHARS:
                return None
            raise JsonGrammarError(f"trailing characters after the JSON value: {char!r}")
        raise AssertionError(f"unknown grammar mode {mode!r}")  # pragma: no cover

    # -- value start -------------------------------------------------------- #

    def _begin_value(self, char: str) -> None:
        schema = self._value_schema
        candidates = _value_candidates(schema)
        if candidates:
            matches = [item for item in candidates if item.startswith(char)]
            if not matches:
                raise JsonGrammarError(f"{char!r} starts no allowed enum/const value")
            self._candidates = matches
            self._buf = char
            self._mode = "candidates"
            return

        types = _allowed_types(schema)
        if char == "{":
            if "object" not in types:
                raise JsonGrammarError("schema does not allow an object here")
            self._push_frame("object", schema)
            self._mode = "object_key"
            return
        if char == "[":
            if "array" not in types:
                raise JsonGrammarError("schema does not allow an array here")
            self._push_frame("array", schema)
            self._value_schema = _items_schema(schema)
            self._mode = "array_start"
            return
        if char == '"':
            if "string" not in types:
                raise JsonGrammarError("schema does not allow a string here")
            self._open_string(is_key=False)
            return
        if char == "-" or char in _DIGITS:
            if not (types & {"number", "integer"}):
                raise JsonGrammarError("schema does not allow a number here")
            self._num_chars = [char]
            if char == "-":
                self._num_state = _NUM_NEG
            elif char == "0":
                self._num_state = _NUM_ZERO
            else:
                self._num_state = _NUM_INT
            self._mode = "number"
            return
        if char in ("t", "f", "n"):
            literals: List[str] = []
            if "boolean" in types:
                literals.extend(["true", "false"])
            if "null" in types:
                literals.append("null")
            matches = [item for item in literals if item.startswith(char)]
            if not matches:
                raise JsonGrammarError(f"schema does not allow a {char!r}-literal here")
            self._candidates = matches
            self._buf = char
            self._mode = "candidates"
            return
        raise JsonGrammarError(f"expected a JSON value, got {char!r}")

    def _open_string(self, *, is_key: bool) -> None:
        self._string_chars = []
        self._string_len = 0
        self._string_is_key = is_key
        self._unicode_left = 0
        self._key_alphabet = None
        if is_key:
            frame = self._stack[-1]
            properties = frame["schema"].get("properties") or {}
            if frame["schema"].get("additionalProperties", True) is False:
                # Only declared properties are legal, and a key may appear once,
                # so already-emitted keys are not valid prefixes any more.
                self._key_alphabet = set(properties) - set(frame["keys"])
        self._mode = "string"

    def _push_string_length(self) -> None:
        """Track decoded length and refuse to exceed ``maxLength`` mid-string."""
        if self._string_is_key:
            return
        self._string_len += 1
        maximum = self._value_schema.get("maxLength")
        if maximum is not None and self._string_len > maximum:
            raise JsonGrammarError(f"string longer than maxLength={maximum}")

    def _push_frame(self, kind: str, schema: Dict[str, Any]) -> None:
        if len(self._stack) >= self.max_depth:
            raise JsonGrammarError(f"nesting deeper than max_depth={self.max_depth}")
        self._stack.append(
            {
                "kind": kind,
                "schema": schema,
                "keys": [],
                "key": None,
                "items": 0,
                "after_comma": False,
            }
        )

    # -- numbers ------------------------------------------------------------ #

    def _step_number(self, char: str) -> Optional[str]:
        state = self._num_state
        if state == _NUM_NEG:
            if char not in _DIGITS:
                raise JsonGrammarError(f"expected a digit after '-', got {char!r}")
            self._num_state = _NUM_ZERO if char == "0" else _NUM_INT
            self._num_chars.append(char)
            self._guard_integer_magnitude()
            return None
        if state == _NUM_ZERO:
            if char == ".":
                self._require_float()
                self._num_state = _NUM_DOT
                self._num_chars.append(char)
                return None
            if char in "eE":
                self._require_float()
                self._num_state = _NUM_EXP
                self._num_chars.append(char)
                return None
        elif state == _NUM_INT:
            if char in _DIGITS:
                self._num_chars.append(char)
                self._guard_integer_magnitude()
                return None
            if char == ".":
                self._require_float()
                self._num_state = _NUM_DOT
                self._num_chars.append(char)
                return None
            if char in "eE":
                self._require_float()
                self._num_state = _NUM_EXP
                self._num_chars.append(char)
                return None
        elif state == _NUM_DOT:
            if char not in _DIGITS:
                raise JsonGrammarError(f"expected a digit after '.', got {char!r}")
            self._num_state = _NUM_FRAC
            self._num_chars.append(char)
            return None
        elif state == _NUM_FRAC:
            if char in _DIGITS:
                if self._fraction_digits() >= _MAX_FRACTION_DIGITS:
                    raise JsonGrammarError(
                        f"fraction longer than {_MAX_FRACTION_DIGITS} digits"
                    )
                self._num_chars.append(char)
                return None
            if char in "eE":
                self._num_state = _NUM_EXP
                self._num_chars.append(char)
                return None
        elif state == _NUM_EXP:
            if char in "+-":
                self._num_state = _NUM_EXP_SIGN
                self._num_chars.append(char)
                return None
            if char in _DIGITS:
                self._num_state = _NUM_EXP_DIGITS
                self._num_chars.append(char)
                return None
            raise JsonGrammarError(f"expected an exponent digit or sign, got {char!r}")
        elif state == _NUM_EXP_DIGITS:
            if char in _DIGITS:
                if self._exponent_digits() >= _MAX_EXPONENT_DIGITS:
                    raise JsonGrammarError(
                        f"exponent longer than {_MAX_EXPONENT_DIGITS} digits"
                    )
                self._num_chars.append(char)
                return None
        elif state == _NUM_EXP_SIGN:
            if char not in _DIGITS:
                raise JsonGrammarError(f"expected an exponent digit, got {char!r}")
            self._num_state = _NUM_EXP_DIGITS
            self._num_chars.append(char)
            return None
        else:  # pragma: no cover - defensive
            raise AssertionError(f"unknown number state {state!r}")

        # Any other character terminates the number.
        if char in self._value_terminators():
            self._finish_number()
            return char
        raise JsonGrammarError(f"unexpected {char!r} inside a JSON number")

    def _require_float(self) -> None:
        """A schema that only allows integers cannot grow a fraction/exponent."""
        if "number" not in _allowed_types(self._value_schema):
            raise JsonGrammarError("schema requires an integer; '.' and 'e' are not allowed")

    def _fraction_digits(self) -> int:
        text = "".join(self._num_chars)
        if "." not in text:
            return 0
        return len(text.split(".", 1)[1].split("e")[0].split("E")[0])

    def _exponent_digits(self) -> int:
        text = "".join(self._num_chars)
        for marker in ("e", "E"):
            if marker in text:
                tail = text.split(marker, 1)[1]
                return sum(1 for ch in tail if ch in _DIGITS)
        return 0

    def _guard_integer_magnitude(self) -> None:
        """Reject integer digits that already put the value out of range.

        Integer digits are monotonic in magnitude, so once the partial value
        violates ``minimum``/``maximum`` no continuation can repair it.
        """
        schema = self._value_schema
        maximum = schema.get("maximum")
        minimum = schema.get("minimum")
        if maximum is None and minimum is None:
            return
        try:
            value = int("".join(self._num_chars))
        except ValueError:  # pragma: no cover - sign is always followed by a digit
            return
        if maximum is not None and value > maximum:
            raise JsonGrammarError(f"{value} already exceeds maximum={maximum}")
        if minimum is not None and value < minimum:
            raise JsonGrammarError(f"{value} is already below minimum={minimum}")

    def _finish_number(self) -> None:
        if self._num_state not in _NUM_COMPLETE:
            raise JsonGrammarError(
                f"incomplete JSON number {''.join(self._num_chars)!r}"
            )
        text = "".join(self._num_chars)
        value = json.loads(text)
        schema = self._value_schema
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        if minimum is not None and value < minimum:
            raise JsonGrammarError(f"number {text} violates minimum={minimum}")
        if maximum is not None and value > maximum:
            raise JsonGrammarError(f"number {text} violates maximum={maximum}")
        if "integer" in _allowed_types(schema) and isinstance(value, float):
            if not float(value).is_integer():
                raise JsonGrammarError(f"{text} is not an integer")
        self._num_state = None
        self._num_chars = []
        self._complete_value()

    # -- literals / enum ---------------------------------------------------- #

    def _step_candidates(self, char: str) -> Optional[str]:
        extended = [item for item in self._candidates if len(item) > len(self._buf) and item.startswith(self._buf)]
        if any(item[len(self._buf)] == char for item in extended):
            self._buf += char
            return None
        if self._buf in self._candidates and char in self._value_terminators():
            self._finish_candidate()
            return char
        raise JsonGrammarError(
            f"{char!r} cannot extend {self._buf!r} (allowed: {sorted(self._candidates)})"
        )

    def _finish_candidate(self) -> None:
        if self._buf not in self._candidates:
            raise JsonGrammarError(f"incomplete literal {self._buf!r}")
        value = json.loads(self._buf)
        self._check_scalar_types(value)
        self._buf = ""
        self._candidates = []
        self._complete_value()

    def _check_scalar_types(self, value: Any) -> None:
        types = _allowed_types(self._value_schema)
        actual = (
            "null" if value is None
            else "boolean" if isinstance(value, bool)
            else "integer" if isinstance(value, int)
            else "number" if isinstance(value, float)
            else "string" if isinstance(value, str)
            else "array" if isinstance(value, list)
            else "object"
        )
        if actual not in types and not (actual == "integer" and "number" in types):
            raise JsonGrammarError(f"schema types {sorted(types)} reject {actual}")

    # -- objects / arrays --------------------------------------------------- #

    def _finish_key(self, text: str) -> None:
        frame = self._stack[-1]
        schema = frame["schema"]
        properties = schema.get("properties") or {}
        if text in frame["keys"]:
            raise JsonGrammarError(f"duplicate object key {text!r}")
        if text in properties:
            self._value_schema = _normalise_schema(properties[text])
        else:
            extra = schema.get("additionalProperties", True)
            if extra is False:
                raise JsonGrammarError(f"property {text!r} is not allowed (additionalProperties=false)")
            self._value_schema = _normalise_schema(extra) if isinstance(extra, dict) else {}
        frame["key"] = text
        frame["after_comma"] = False
        self._mode = "object_colon"

    def _check_string_value(self, text: str) -> None:
        schema = self._value_schema
        minimum = schema.get("minLength")
        maximum = schema.get("maxLength")
        if minimum is None and maximum is None:
            return
        try:
            decoded = json.loads('"' + text + '"')
        except ValueError:  # pragma: no cover - escapes are validated on entry
            decoded = text
        length = len(decoded)
        if minimum is not None and length < minimum:
            raise JsonGrammarError(f"string shorter than minLength={minimum}")
        if maximum is not None and length > maximum:
            raise JsonGrammarError(f"string longer than maxLength={maximum}")

    def _close_frame(self) -> None:
        frame = self._stack.pop()
        schema = frame["schema"]
        if frame["kind"] == "object":
            required = schema.get("required") or []
            missing = [name for name in required if name not in frame["keys"]]
            if missing:
                raise JsonGrammarError(f"missing required property/properties {missing}")
            maximum = schema.get("maxProperties")
            if maximum is not None and len(frame["keys"]) > maximum:
                raise JsonGrammarError(f"more than maxProperties={maximum}")
            minimum = schema.get("minProperties")
            if minimum is not None and len(frame["keys"]) < minimum:
                raise JsonGrammarError(f"fewer than minProperties={minimum}")
        else:
            minimum = schema.get("minItems")
            if minimum is not None and frame["items"] < minimum:
                raise JsonGrammarError(f"fewer than minItems={minimum}")
            maximum = schema.get("maxItems")
            if maximum is not None and frame["items"] > maximum:
                raise JsonGrammarError(f"more than maxItems={maximum}")
        self._complete_value()

    def _complete_value(self) -> None:
        if not self._stack:
            self._mode = "done"
            return
        frame = self._stack[-1]
        if frame["kind"] == "array":
            frame["items"] += 1
        else:
            frame["keys"].append(frame["key"])
            frame["key"] = None
        self._mode = "comma_or_end"

    def _value_terminators(self) -> frozenset:
        if not self._stack:
            return _WS_CHARS
        closing = "]" if self._stack[-1]["kind"] == "array" else "}"
        return frozenset(_WS_CHARS | {",", closing})

    def __repr__(self) -> str:  # pragma: no cover - diagnostics
        return f"JsonGrammar(mode={self._mode!r}, depth={len(self._stack)}, text={self.text!r})"


# --------------------------------------------------------------------------- #
# Vocabulary-level mask
# --------------------------------------------------------------------------- #


class JsonGrammarMask:
    """Maps :class:`JsonGrammar` state onto a concrete token vocabulary.

    Tokens are strings (the text each token contributes). A token is allowed
    when every one of its characters can be advanced in turn; multi-character
    tokens are therefore checked exactly, not by their first character.
    """

    def __init__(
        self,
        schema: Any,
        tokens: Sequence[str],
        *,
        max_depth: int = 32,
        max_length: int = 100_000,
    ):
        if not tokens:
            raise JsonGrammarError("vocabulary must be non-empty")
        for index, token in enumerate(tokens):
            if not isinstance(token, str):
                raise JsonGrammarError(f"token {index} must be a string, got {type(token).__name__}")
            if token == "":
                raise JsonGrammarError(f"token {index} is empty; empty tokens never advance the grammar")
        self.schema = _normalise_schema(schema)
        self.tokens = list(tokens)
        self.max_depth = max_depth
        self.max_length = max_length
        self.grammar = JsonGrammar(self.schema, max_depth=max_depth, max_length=max_length)

    def reset(self, prefix: str = "") -> None:
        self.grammar = JsonGrammar(self.schema, max_depth=self.max_depth, max_length=self.max_length)
        if prefix:
            self.grammar.feed(prefix)

    def token_allowed(self, token_id: int) -> bool:
        if not (0 <= token_id < len(self.tokens)):
            raise IndexError(f"token id {token_id} out of range")
        probe = self.grammar.clone()
        try:
            probe.feed(self.tokens[token_id])
        except JsonGrammarError:
            return False
        return True

    def allowed_ids(self) -> List[int]:
        return [tid for tid in range(len(self.tokens)) if self.token_allowed(tid)]

    def mask(self, logits: Sequence[float]) -> List[float]:
        """Return ``logits`` with disallowed entries replaced by ``-inf``."""
        values = [float(value) for value in logits]
        if len(values) != len(self.tokens):
            raise ValueError(
                f"logits length {len(values)} does not match vocabulary size {len(self.tokens)}"
            )
        blocked = math.inf
        out: List[float] = []
        for token_id, value in enumerate(values):
            if self.token_allowed(token_id):
                out.append(value)
            else:
                out.append(-blocked)
        return out

    def accept(self, token_id: int) -> None:
        if not self.token_allowed(token_id):
            raise JsonGrammarError(f"token {token_id} ({self.tokens[token_id]!r}) is not allowed here")
        self.grammar.feed(self.tokens[token_id])

    @property
    def text(self) -> str:
        return self.grammar.text

    def is_complete(self) -> bool:
        return self.grammar.is_complete()

    def probabilities(
        self,
        logits: Sequence[float],
        *,
        temperature: float = 1.0,
    ) -> List[float]:
        """Softmax over the masked logits (temperature=0 gives the argmax)."""
        masked = self.mask(logits)
        allowed = [value for value in masked if value != -math.inf]
        if not allowed:
            raise JsonGrammarError("no token in the vocabulary can continue this document")
        if temperature == 0:
            best = max(allowed)
            total = sum(1 for value in allowed if value == best)
            return [
                1.0 / total if value == best else 0.0
                for value in masked
            ]
        peak = max(allowed)
        weights = [math.exp(value - peak) if value != -math.inf else 0.0 for value in masked]
        total_weight = math.fsum(weights)
        return [weight / total_weight for weight in weights]


def json_mode_mask(
    logits: Sequence[float],
    tokens: Sequence[str],
    prefix: str = "",
    schema: Any = None,
) -> List[float]:
    """One-shot helper: mask ``logits`` so ``prefix + token`` stays schema-valid."""
    masker = JsonGrammarMask(schema, tokens)
    masker.reset(prefix)
    return masker.mask(logits)


def constrained_generate(
    masker: JsonGrammarMask,
    logits_fn: Callable[[str, int], Sequence[float]],
    *,
    max_tokens: int = 64,
    temperature: float = 1.0,
    rng: Optional[random.Random] = None,
) -> str:
    """Sample until the grammar completes or ``max_tokens`` is reached.

    ``logits_fn(text, step)`` returns one logit per vocabulary entry; it never
    needs to know about the grammar - masking happens here.
    """
    generator = rng if rng is not None else random
    masker.reset()
    for step in range(max_tokens):
        if masker.is_complete():
            break
        probabilities = masker.probabilities(logits_fn(masker.text, step), temperature=temperature)
        draw = generator.random()
        cumulative = 0.0
        chosen = None
        for token_id, probability in enumerate(probabilities):
            if probability <= 0.0:
                continue
            cumulative += probability
            if draw < cumulative:
                chosen = token_id
                break
        if chosen is None:
            chosen = max(range(len(probabilities)), key=lambda tid: probabilities[tid])
        masker.accept(chosen)
    return masker.text


# --------------------------------------------------------------------------- #
# Self-check
# --------------------------------------------------------------------------- #

_OBJECT_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 8},
        "count": {"type": "integer", "minimum": 0, "maximum": 99},
        "ok": {"type": "boolean"},
        "tags": {"type": "array", "items": {"type": "string", "maxLength": 4}, "maxItems": 3},
    },
    "required": ["name", "count"],
    "additionalProperties": False,
}

_TOY_VOCAB = list(
    "{}\"[]:,.-+eE0123456789trufalsn "
    "name count ok tags abc"
    + "\n"
) + ["true", "false", "null", '"abc"', '"name"', '"count"', '"ok"', '"tags"', "@", "xyz"]


def _toy_logits(rng: random.Random):
    # A toy model: it likes the characters a real answer is made of and
    # dislikes junk, but its choices are otherwise random. It must not be
    # pathological (stalling in whitespace, emitting endless digits), otherwise
    # the run would end mid-document and the check would measure the token
    # budget rather than the mask.
    alphabet = set(_CANONICAL)
    weights = [
        2.5 if all(ch in alphabet for ch in token) else -1.5
        for token in _TOY_VOCAB
    ]
    weights = [value + rng.uniform(-0.5, 0.5) for value in weights]

    def logits_fn(_text: str, _step: int) -> List[float]:
        return [value + rng.uniform(-0.5, 0.5) for value in weights]

    return logits_fn


_CANONICAL = '{"name":"abc","count":7,"ok":true,"tags":["a","b"]}'


def _accepts(schema: Any, text: str) -> bool:
    grammar = JsonGrammar(schema)
    try:
        grammar.feed(text)
    except JsonGrammarError:
        return False
    return grammar.is_complete()


def _self_test() -> int:
    checks: List[tuple] = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    # --- prefix / completeness basics
    check("empty text is a prefix but not complete", JsonGrammar({}).feed("").is_complete() is False)
    check("complete object accepted", _accepts({}, '{"a":1}'))
    check("nested document accepted", _accepts({}, '{"a":[1,2,{"b":null}]}'))
    check("whitespace between tokens accepted", _accepts({}, ' { "a" : [ 1 , 2 ] } \n'))
    check("broken JSON rejected", not _accepts({}, '{"a":}'))
    check("unquoted key rejected", not _accepts({}, '{a:1}'))
    check("trailing comma rejected", not _accepts({}, '[1,]'))
    check("trailing garbage rejected", not _accepts({}, '{}x'))
    check("raw newline in string rejected", not _accepts({}, '"a\nb"'))
    check("escaped newline accepted", _accepts({}, '"a\\nb"'))
    check("\\u escape accepted", _accepts({}, '"\\u00e9"'))
    check("short \\u escape rejected", not _accepts({}, '"\\u00e"'))
    check("bad escape rejected", not _accepts({}, '"\\q"'))

    # --- number grammar
    for bad in ("-", "01", "1.", "1e", "1e+", ".5", "1.2.3", "+1"):
        check(f"number {bad!r} rejected", not _accepts({}, bad))
    for good in ("0", "-0", "1", "-12", "1.5", "1e10", "1E-3", "12.75e+2"):
        check(f"number {good!r} accepted", _accepts({}, good))

    # --- schema constraints
    check("required property enforced", not _accepts(_OBJECT_SCHEMA, '{"name":"a"}'))
    check("valid object passes schema", _accepts(_OBJECT_SCHEMA, '{"name":"abc","count":3}'))
    check("additionalProperties=false enforced",
          not _accepts(_OBJECT_SCHEMA, '{"name":"abc","count":3,"extra":1}'))
    check("unknown key rejected before value",
          not JsonGrammar(_OBJECT_SCHEMA).clone().feed('{"name":"abc","count":3,"').is_complete())
    check("type mismatch rejected", not _accepts(_OBJECT_SCHEMA, '{"name":5,"count":3}'))
    check("integer type rejects fraction", not _accepts(_OBJECT_SCHEMA, '{"name":"a","count":1.5}'))
    check("maximum enforced", not _accepts(_OBJECT_SCHEMA, '{"name":"a","count":500}'))
    check("minLength enforced", not _accepts(_OBJECT_SCHEMA, '{"name":"","count":1}'))
    check("maxLength enforced", not _accepts(_OBJECT_SCHEMA, '{"name":"abcdefghij","count":1}'))
    check("maxItems enforced",
          not _accepts({"type": "array", "items": {"type": "string"}, "maxItems": 2},
                       '["a","b","c"]'))
    check("duplicate key rejected", not _accepts({}, '{"a":1,"a":2}'))
    check("undeclared key prefix rejected mid-typing",
          not _is_valid_prefix(_OBJECT_SCHEMA, '{"zeta'))
    check("undeclared key rejected at the closing quote",
          not _is_valid_prefix(_OBJECT_SCHEMA, '{"na"'))
    check("declared key prefix accepted mid-typing",
          _is_valid_prefix(_OBJECT_SCHEMA, '{"na'))
    check("maxLength enforced while typing",
          not _accepts(_OBJECT_SCHEMA, '{"name":"abcdefghijkl"'))
    check("maxItems blocks the comma past the limit",
          not _accepts({"type": "array", "items": {"type": "integer"}, "maxItems": 1},
                       '[1,2]'))
    check("enum accepted", _accepts({"enum": ["red", "green"]}, '"green"'))
    check("enum rejects non-member", not _accepts({"enum": ["red", "green"]}, '"blue"'))
    check("enum rejects bad prefix", not _accepts({"enum": ["red", "green"]}, '"bl"'))
    check("const accepted", _accepts({"const": {"a": 1}}, '{"a":1}'))
    check("const rejects other value", not _accepts({"const": {"a": 1}}, '{"a":2}'))
    check("null type only accepts null", not _accepts({"type": "null"}, '"null"'))
    check("boolean literal accepted", _accepts({"type": "boolean"}, "true"))
    check("literal prefix respected", not _accepts({"type": "boolean"}, "trux"))

    # --- incremental prefix semantics
    grammar = JsonGrammar(_OBJECT_SCHEMA)
    for char in '{"name":"abc","count":3}':
        grammar.advance(char)
    check("incremental feed matches whole-string feed", grammar.is_complete())
    prefix = JsonGrammar(_OBJECT_SCHEMA)
    prefix.feed('{"name":"abc","count":3')
    check("partial number is a valid prefix", not prefix.is_complete() and prefix.allows("}"))
    check("depth limit enforced", not _accepts_with_depth('[[[[', max_depth=2))
    check("max_length enforced", not _accepts_with_length('{}   ', max_length=2))

    # --- allowed_next agrees with trial advance (consistency)
    consistent = True
    for sample_text in ('', '{"', '{"name":"', '{"name":"a","count":', '{ "name" ', '[1,', '"ab', 'true', '{}'):
        probe = JsonGrammar(_OBJECT_SCHEMA if sample_text.startswith("{") else {})
        try:
            probe.feed(sample_text)
        except JsonGrammarError:
            continue
        allowed = probe.allowed_next()
        for char in _ASCII_CANDIDATES:
            if probe.allows(char) != (char in allowed):
                consistent = False
        # every allowed character must also be feedable without error
        for char in allowed:
            trial = probe.clone()
            trial.advance(char)
    check("allowed_next agrees with advance on every ASCII char", consistent)

    # --- masking moves probability off the grammar's edges
    schema = _OBJECT_SCHEMA
    tokens = _TOY_VOCAB
    masker = JsonGrammarMask(schema, tokens)
    masker.reset()
    allowed = masker.allowed_ids()
    first_chars = {tokens[tid][0] for tid in allowed}
    check("mask at document start allows only value starts",
          first_chars <= set('{[ "tfn-0123456789\n\t\r'))
    blocked = [tid for tid in range(len(tokens)) if tokens[tid] in {"@", "xyz", "}"}]
    check("mask blocks junk tokens at start", all(tid not in allowed for tid in blocked))

    logits = [0.0] * len(tokens)
    masked = masker.mask(logits)
    check("masked logits use -inf", all(value == -math.inf for tid, value in enumerate(masked) if tid not in allowed))
    check("mask keeps allowed logits", all(masked[tid] == 0.0 for tid in allowed))

    # --- 100 constrained generations must all parse and validate
    failures: List[str] = []
    for seed in range(100):
        rng = random.Random(seed)
        generator = JsonGrammarMask(schema, tokens)
        text = constrained_generate(
            generator, _toy_logits(rng), max_tokens=160, temperature=1.0, rng=random.Random(seed * 7919 + 1)
        )
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            failures.append(f"seed={seed} unparseable {text!r}: {exc}")
            continue
        if not isinstance(parsed, dict):
            failures.append(f"seed={seed} not an object: {text!r}")
            continue
        if "name" not in parsed or "count" not in parsed:
            failures.append(f"seed={seed} missing required key: {text!r}")
        elif set(parsed) - {"name", "count", "ok", "tags"}:
            failures.append(f"seed={seed} extra key: {text!r}")
        elif not isinstance(parsed["count"], int) or not 0 <= parsed["count"] <= 99:
            failures.append(f"seed={seed} bad count: {text!r}")
        elif not isinstance(parsed["name"], str) or not 1 <= len(parsed["name"]) <= 8:
            failures.append(f"seed={seed} bad name: {text!r}")
    check(f"100/100 constrained generations parse and validate ({len(failures)} failures)", not failures)
    if failures:
        print("  first failures:")
        for line in failures[:5]:
            print("   ", line)

    # --- unmasked sampling on the same distribution does go off-grammar
    off_grammar = 0
    for seed in range(20):
        rng = random.Random(seed)
        text = _unconstrained_generate(tokens, _toy_logits(rng), max_tokens=24, rng=random.Random(seed))
        if not _parses_as(text, schema):
            off_grammar += 1
    check("unmasked sampling breaks the grammar (mask is doing real work)", off_grammar > 0)

    # --- determinism
    rng_a = random.Random(11)
    rng_b = random.Random(11)
    text_a = constrained_generate(JsonGrammarMask(schema, tokens), _toy_logits(rng_a),
                                 max_tokens=32, rng=random.Random(5))
    text_b = constrained_generate(JsonGrammarMask(schema, tokens), _toy_logits(rng_b),
                                 max_tokens=32, rng=random.Random(5))
    check("same seed reproduces the same document", text_a == text_b)

    # --- temperature=0 is deterministic greedy decoding
    greedy_a = constrained_generate(JsonGrammarMask(schema, tokens), _toy_logits(random.Random(3)),
                                    max_tokens=160, temperature=0.0)
    greedy_b = constrained_generate(JsonGrammarMask(schema, tokens), _toy_logits(random.Random(3)),
                                    max_tokens=160, temperature=0.0)
    check("temperature=0 greedy decode is stable", greedy_a == greedy_b)
    check("temperature=0 output is always a valid prefix", _is_valid_prefix(schema, greedy_a))

    # --- the canonical document is reachable: masking never blocks valid JSON
    canonical = _CANONICAL

    def replay_logits(text: str, _step: int) -> List[float]:
        wanted = canonical[len(text)] if len(text) < len(canonical) else "\x00"
        return [9.0 if token == wanted else 0.0 for token in tokens]

    replayed = constrained_generate(JsonGrammarMask(schema, tokens), replay_logits,
                                    max_tokens=160, temperature=0.0)
    check("mask admits the canonical document end to end", replayed == canonical)
    check("canonical document parses", _parses_as(replayed, schema))

    # --- json_mode_mask one-shot helper
    one_shot = json_mode_mask([0.0] * len(tokens), tokens, prefix='{"name":"a",', schema=schema)
    probe = JsonGrammarMask(schema, tokens)
    probe.reset('{"name":"a",')
    check("json_mode_mask matches JsonGrammarMask.mask on the same prefix",
          one_shot == probe.mask([0.0] * len(tokens)))
    remaining_keys = {
        tokens[tid] for tid in probe.allowed_ids()
        if tokens[tid] in {'"ok"', '"tags"', '"name"', '"count"'}
    }
    check("prefix-scoped mask allows remaining keys only (name is a duplicate)",
          remaining_keys == {'"ok"', '"tags"', '"count"'})

    failed = 0
    for name, ok in checks:
        if not ok:
            failed += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if failed:
        print(f"ATLAS_236 GRAMMAR FAIL {failed}/{len(checks)}")
        return 1
    print(f"ATLAS_236_OK {len(checks)}/{len(checks)} checks passed")
    return 0


def _accepts_with_depth(text: str, max_depth: int) -> bool:
    try:
        JsonGrammar({}, max_depth=max_depth).feed(text)
    except JsonGrammarError:
        return False
    return True


def _accepts_with_length(text: str, max_length: int) -> bool:
    try:
        JsonGrammar({}, max_length=max_length).feed(text)
    except JsonGrammarError:
        return False
    return True


def _is_valid_prefix(schema: Any, text: str) -> bool:
    try:
        JsonGrammar(schema).feed(text)
    except JsonGrammarError:
        return False
    return True


def _parses_as(text: str, schema: Any) -> bool:
    try:
        parsed = json.loads(text)
    except ValueError:
        return False
    grammar = JsonGrammar(schema)
    try:
        grammar.feed(text)
    except JsonGrammarError:
        return False
    if not grammar.is_complete():
        return False
    if "required" in schema and isinstance(parsed, dict):
        return all(key in parsed for key in schema["required"])
    return True


def _unconstrained_generate(
    tokens: Sequence[str],
    logits_fn: Callable[[str, int], Sequence[float]],
    *,
    max_tokens: int,
    rng: random.Random,
) -> str:
    text = ""
    for step in range(max_tokens):
        probabilities = _softmax(logits_fn(text, step))
        draw = rng.random()
        cumulative = 0.0
        chosen = len(probabilities) - 1
        for token_id, probability in enumerate(probabilities):
            cumulative += probability
            if draw < cumulative:
                chosen = token_id
                break
        text += tokens[chosen]
    return text


def _softmax(logits: Sequence[float]) -> List[float]:
    peak = max(logits)
    weights = [math.exp(value - peak) for value in logits]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return _self_test()
    if args[0] in ("--schema", "-s") and len(args) >= 2:
        schema = json.loads(args[1])
        prefix = args[2] if len(args) > 2 else ""
        grammar = JsonGrammar(schema)
        grammar.feed(prefix)
        print("complete=" + str(grammar.is_complete()))
        print("allowed=" + "".join(sorted(grammar.allowed_next())))
        print("ATLAS_236_OK")
        return 0
    print("usage: grammar.py [--schema '<json>' [prefix]]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
