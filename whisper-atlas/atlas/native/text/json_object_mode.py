"""JSON object mode (response_format: {type: json_object}) enforcer.

Pillar 3 of Whisper ATLAS v3.0 Zero-Wrapper: native structured output, no llama.cpp.

`JSONObjectEnforcer` is a character-level pushdown automaton over RFC 8259 JSON
that accepts a response only if it is a single top-level OBJECT. It is fed text
one character at a time, so it can run during token streaming: after each piece
it reports whether the text so far is still a valid prefix (`viable`) and whether
the object is finished (`complete`). Trailing whitespace after the object is
allowed; any other trailing text is rejected.

`validate_json_object` runs the enforcer over a full response and then parses it
with the standard library, so the enforcer and the parser must agree.

Run directly for the self-test; a passing run prints JSON_OBJECT_MODE_PASS.
"""
from __future__ import annotations

import json
import random
import sys
from typing import Any, Optional, Tuple

_WS = " \t\n\r"
_DIGITS = "0123456789"
_HEX = "0123456789abcdefABCDEF"
_ESC = "\"\\/bfnrt"

# States
_WS_START = "WS_START"    # before the top-level '{'
_VALUE = "VALUE"          # expecting any value
_OBJ_FIRST = "OBJ_FIRST"  # just after '{': key or '}'
_OBJ_KEY = "OBJ_KEY"      # after ',' in an object: key required
_KEY = "KEY"              # inside an object key string
_COLON = "COLON"          # after key, expecting ':'
_ARR_FIRST = "ARR_FIRST"  # just after '[': value or ']'
_AFTER = "AFTER"          # after a value: ',' or closer
_STR = "STR"              # inside a value string
_STR_ESC = "STR_ESC"      # after backslash in a string
_STR_U = "STR_U"          # inside \uXXXX (count in self._hex_left)
_NUM_MINUS = "NUM_MINUS"
_NUM_ZERO = "NUM_ZERO"
_NUM_INT = "NUM_INT"
_NUM_DOT = "NUM_DOT"
_NUM_FRAC = "NUM_FRAC"
_NUM_E = "NUM_E"
_NUM_ESIGN = "NUM_ESIGN"
_NUM_EXP = "NUM_EXP"
_LIT = "LIT"              # inside true/false/null (pending chars in self._lit)
_DONE = "DONE"

_NUM_COMPLETE = {_NUM_ZERO, _NUM_INT, _NUM_FRAC, _NUM_EXP}
_NUM_STATES = {_NUM_MINUS, _NUM_ZERO, _NUM_INT, _NUM_DOT, _NUM_FRAC, _NUM_E, _NUM_ESIGN, _NUM_EXP}


class JSONObjectEnforcer:
    """Incremental validator. Feed characters; query `viable` and `complete`."""

    def __init__(self) -> None:
        self._state = _WS_START
        self._stack: list = []     # '{' or '[' for each open container
        self._hex_left = 0
        self._lit = ""
        self._failed_at: Optional[int] = None
        self._pos = 0

    @property
    def viable(self) -> bool:
        return self._failed_at is None

    @property
    def complete(self) -> bool:
        return self.viable and self._state == _DONE

    @property
    def error_position(self) -> Optional[int]:
        return self._failed_at

    def feed(self, text: str) -> bool:
        """Feed text. Returns `viable` after consuming it."""
        for ch in text:
            if not self.viable:
                break
            if not self._step(ch):
                self._failed_at = self._pos
            self._pos += 1
        return self.viable

    # -- transitions --------------------------------------------------------

    def _after_value(self) -> None:
        self._state = _AFTER if self._stack else _DONE

    def _close(self, opener: str) -> None:
        self._stack.pop()
        self._after_value()

    def _start_value(self, ch: str) -> bool:
        if ch in _WS:
            return True
        if ch == "{":
            self._stack.append("{")
            self._state = _OBJ_FIRST
        elif ch == "[":
            self._stack.append("[")
            self._state = _ARR_FIRST
        elif ch == '"':
            self._state = _STR
        elif ch == "-":
            self._state = _NUM_MINUS
        elif ch in _DIGITS:
            self._state = _NUM_ZERO if ch == "0" else _NUM_INT
        elif ch == "t":
            self._state, self._lit = _LIT, "rue"
        elif ch == "f":
            self._state, self._lit = _LIT, "alse"
        elif ch == "n":
            self._state, self._lit = _LIT, "ull"
        else:
            return False
        return True

    def _step(self, ch: str) -> bool:
        s = self._state

        if s == _WS_START:
            if ch in _WS:
                return True
            if ch == "{":
                self._stack.append("{")
                self._state = _OBJ_FIRST
                return True
            return False  # object mode: top level must be an object

        if s == _DONE:
            return ch in _WS

        if s == _VALUE:
            return self._start_value(ch)

        if s == _OBJ_FIRST:
            if ch in _WS:
                return True
            if ch == '"':
                self._state = _KEY
                return True
            if ch == "}":
                self._close("{")
                return True
            return False

        if s == _OBJ_KEY:
            if ch in _WS:
                return True
            if ch == '"':
                self._state = _KEY
                return True
            return False  # trailing comma or non-key

        if s == _KEY:
            if ch == '"':
                self._state = _COLON
                return True
            return self._string_char(ch, after_state=_COLON)

        if s == _COLON:
            if ch in _WS:
                return True
            if ch == ":":
                self._state = _VALUE
                return True
            return False

        if s == _ARR_FIRST:
            if ch in _WS:
                return True
            if ch == "]":
                self._close("[")
                return True
            self._state = _VALUE
            return self._start_value(ch)

        if s == _AFTER:
            if ch in _WS:
                return True
            if ch == ",":
                self._state = _OBJ_KEY if self._stack[-1] == "{" else _VALUE
                return True
            if ch == "}" and self._stack[-1] == "{":
                self._close("{")
                return True
            if ch == "]" and self._stack[-1] == "[":
                self._close("[")
                return True
            return False

        if s == _STR:
            return self._string_char(ch, after_state=None)

        if s == _STR_ESC:
            if ch in _ESC:
                self._state = _STR
                return True
            if ch == "u":
                self._state, self._hex_left = _STR_U, 4
                return True
            return False

        if s == _STR_U:
            if ch in _HEX:
                self._hex_left -= 1
                if self._hex_left == 0:
                    self._state = _STR
                return True
            return False

        if s == _LIT:
            if self._lit and ch == self._lit[0]:
                self._lit = self._lit[1:]
                if not self._lit:
                    self._after_value()
                return True
            return False

        if s in _NUM_STATES:
            return self._number_char(ch)

        raise AssertionError(f"unknown state {s}")

    def _string_char(self, ch: str, after_state: Optional[str]) -> bool:
        """Handle one char inside a string (key or value). after_state: where a key's close goes."""
        if ch == "\\":
            self._state = _STR_ESC
            return True
        if ch == '"':
            if after_state is None:
                self._after_value()
            else:
                self._state = after_state
            return True
        if ord(ch) < 0x20:
            return False  # control characters must be escaped
        return True

    def _number_char(self, ch: str) -> bool:
        s = self._state
        if s == _NUM_MINUS:
            if ch == "0":
                self._state = _NUM_ZERO
                return True
            if ch in _DIGITS:
                self._state = _NUM_INT
                return True
            return False
        if s == _NUM_DOT:
            if ch in _DIGITS:
                self._state = _NUM_FRAC
                return True
            return False
        if s == _NUM_E:
            if ch in "+-":
                self._state = _NUM_ESIGN
                return True
            if ch in _DIGITS:
                self._state = _NUM_EXP
                return True
            return False
        if s == _NUM_ESIGN:
            if ch in _DIGITS:
                self._state = _NUM_EXP
                return True
            return False

        # Complete-able states: continue or finalize and reprocess the char.
        if s in (_NUM_ZERO, _NUM_INT, _NUM_FRAC, _NUM_EXP):
            if ch in _DIGITS and s in (_NUM_INT, _NUM_FRAC, _NUM_EXP):
                return True
            if ch == "." and s in (_NUM_ZERO, _NUM_INT):
                self._state = _NUM_DOT
                return True
            if ch in "eE" and s in (_NUM_ZERO, _NUM_INT, _NUM_FRAC):
                self._state = _NUM_E
                return True
            self._after_value()
            return self._step(ch)
        return False


def validate_json_object(text: str) -> Tuple[bool, Optional[Any], Optional[str]]:
    """Return (ok, parsed_object, error). ok is True only for one complete top-level object."""
    enf = JSONObjectEnforcer()
    enf.feed(text)
    if not enf.viable:
        return False, None, f"invalid JSON at character {enf.error_position}"
    if not enf.complete:
        return False, None, "incomplete JSON object"
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:  # pragma: no cover - enforcer and parser must agree
        return False, None, f"parser disagrees with enforcer: {exc.msg}"
    if not isinstance(obj, dict):  # pragma: no cover - enforcer already rejects non-objects
        return False, None, "top level is not an object"
    return True, obj, None


# ---- Self-test --------------------------------------------------------------

def _random_value(rng: random.Random, depth: int) -> Any:
    kinds = ["int", "float", "str", "bool", "null"]
    if depth < 3:
        kinds += ["obj", "arr"]
    k = rng.choice(kinds)
    if k == "int":
        return rng.randint(-10**9, 10**9)
    if k == "float":
        return rng.uniform(-1e6, 1e6)
    if k == "str":
        pool = 'ab "\\\n\té€😀/'
        return "".join(rng.choice(pool) for _ in range(rng.randint(0, 12)))
    if k == "bool":
        return rng.random() < 0.5
    if k == "null":
        return None
    if k == "arr":
        return [_random_value(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    return {f"k{i}_{rng.randint(0, 99)}": _random_value(rng, depth + 1)
            for i in range(rng.randint(0, 4))}


def _mutate(rng: random.Random, text: str) -> str:
    chars = list(text)
    if not chars:
        return "{"
    op = rng.randrange(3)
    i = rng.randrange(len(chars))
    if op == 0:
        del chars[i]
    elif op == 1:
        chars.insert(i, rng.choice('{}[]",:0-.eE\\ x'))
    else:
        chars[i] = rng.choice('{}[]",:0-.eE\\ x')
    return "".join(chars)


def _self_test() -> list:
    failures: list = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Valid objects accepted, with the parsed value.
    ok, obj, err = validate_json_object('  {"a": 1, "b": [true, false, null], "c": {"d": "x"}}\n ')
    check(ok and obj == {"a": 1, "b": [True, False, None], "c": {"d": "x"}}, f"valid object: {err}")
    ok, obj, _ = validate_json_object("{}")
    check(ok and obj == {}, "empty object should be valid")
    ok, obj, _ = validate_json_object('{"e": "\\u00e9\\n\\"q\\""}')
    check(ok and obj == {"e": "é\n\"q\""}, "escapes not handled")

    # 2. Number grammar edge cases.
    for good in ('{"n": 0}', '{"n": -0}', '{"n": 1e+5}', '{"n": -12.5E-3}', '{"n": 0.0}'):
        check(validate_json_object(good)[0], f"should accept {good}")
    for bad in ('{"n": 01}', '{"n": 1.}', '{"n": .5}', '{"n": -}', '{"n": 1e}', '{"n": +1}'):
        check(not validate_json_object(bad)[0], f"should reject {bad}")

    # 3. Structural rejections: top-level non-object, trailing comma, trailing text, unterminated.
    rejects = {
        "top-level array": '[{"a": 1}]',
        "top-level string": '"hello"',
        "trailing comma": '{"a": 1,}',
        "trailing comma array": '{"a": [1,]}',
        "trailing text": '{"a": 1} extra',
        "two objects": '{"a": 1}{"b": 2}',
        "unterminated": '{"a": "x',
        "missing colon": '{"a" 1}',
        "bare key": '{a: 1}',
        "control char in string": '{"a": "x\ny"}',
        "bad literal": '{"a": tru}',
        "bad escape": '{"a": "\\x"}',
        "short unicode escape": '{"a": "\\u12"}',
    }
    for label, text in rejects.items():
        check(not validate_json_object(text)[0], f"should reject: {label}")

    # 4. Streaming: a valid prefix stays viable at every step; complete only at the end.
    doc = '{"city": "Oslo", "temps": [1.5, -2]}'
    enf = JSONObjectEnforcer()
    for i, ch in enumerate(doc):
        check(enf.feed(ch), f"prefix rejected at {i}")
        check(enf.complete == (i == len(doc) - 1), f"complete flag wrong at {i}")
    check(enf.feed("  \n") and enf.complete, "trailing whitespace should keep complete")
    check(not enf.feed("x") and not enf.viable, "text after object should break viability")
    check(enf.error_position is not None, "error position not recorded")

    # 5. Differential test against json.loads on generated objects and mutated copies.
    rng = random.Random(20261217)
    agree_cases = 0
    for _ in range(400):
        obj = {f"f{i}": _random_value(rng, 0) for i in range(rng.randint(0, 5))}
        text = json.dumps(obj, ensure_ascii=rng.random() < 0.5)
        ok, parsed, err = validate_json_object(text)
        check(ok and parsed == obj, f"generated object rejected: {err} :: {text[:80]}")
        mutated = _mutate(rng, text)
        enf_ok = validate_json_object(mutated)[0]
        try:
            parsed_std = json.loads(mutated)
            std_ok = isinstance(parsed_std, dict)
        except (json.JSONDecodeError, ValueError):
            std_ok = False
        check(enf_ok == std_ok, f"disagreement on {mutated!r}: enforcer={enf_ok} json={std_ok}")
        agree_cases += 1
    check(agree_cases == 400, "differential loop incomplete")

    return failures


def main(argv=None) -> int:
    failures = _self_test()
    if failures:
        for msg in failures[:20]:
            print("FAIL:", msg)
        return 1
    print("self-test checks: 5 groups passed (incl. 400-case differential vs json.loads)")
    print("JSON_OBJECT_MODE_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
