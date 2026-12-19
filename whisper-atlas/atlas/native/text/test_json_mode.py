"""Structured JSON output reliability under constrained decoding (ATLAS3-117).

A character-level JSON prefix validator (a pushdown automaton over objects,
arrays, strings with escapes, numbers and the literals) answers two questions:

* ``prefix_ok(text)``: can ``text`` still be extended into valid JSON?
* ``complete(text)``:  is ``text`` a complete JSON value?

Decoding uses those as the constraint: a token is allowed only when the text
stays a valid prefix, and EOS only when the text is complete. The suite checks:

1. The validator agrees with ``json.loads`` on generated and mutated documents.
2. Constrained decodes over many seeds always produce output that ``json.loads``
   accepts, whenever they finish. The rate of finishing within budget is
   measured and reported, not assumed.

Scope: the constraint guarantees JSON syntax. It does not guarantee that the
keys or value types match a schema; that is measured separately and reported.
"""

from __future__ import annotations

import json
import os
import random
import re
import string
import sys

import numpy as np
import pytest

TEXT = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\native\text"
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (TEXT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import grammar_mask as gm  # noqa: E402

WS = " \t\n\r"
HEX = set(string.hexdigits)
NUM_FULL = re.compile(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?")
NUM_SUFFIXES = ("", "0", ".0", "e0", ".0e0")
LITERALS = ("true", "false", "null")
LIT_CHARS = set(string.ascii_letters + string.digits + ".-+")


def _num_prefix_ok(buf: str) -> bool:
    return any(NUM_FULL.fullmatch(buf + s) for s in NUM_SUFFIXES)


def _num_complete(buf: str) -> bool:
    return NUM_FULL.fullmatch(buf) is not None


def _lit_prefix_ok(buf: str) -> bool:
    return any(lit.startswith(buf) for lit in LITERALS)


class JsonPrefix:
    """Incremental JSON validator. ``feed`` returns False once the text cannot be valid JSON."""

    def __init__(self):
        self.stack: list[str] = []
        self.state = "VALUE"
        self.in_str = False
        self.is_key = False
        self.esc = False
        self.uhex = 0
        self.lit: str | None = None
        self.dead = False

    def _value_done(self):
        self.state = "AFTER" if self.stack else "DONE"

    def _fail(self):
        self.dead = True
        return False

    def feed(self, c: str) -> bool:
        if self.dead:
            return False
        if self.in_str:
            if self.esc:
                if c in '"\\/bfnrt':
                    self.esc = False
                elif c == "u":
                    self.esc, self.uhex = False, 4
                else:
                    return self._fail()
            elif self.uhex:
                if c in HEX:
                    self.uhex -= 1
                else:
                    return self._fail()
            elif c == "\\":
                self.esc = True
            elif c == '"':
                self.in_str = False
                if self.is_key:
                    self.state = "COLON"
                else:
                    self._value_done()
            elif ord(c) < 0x20:
                return self._fail()
            return True
        if self.lit is not None:
            if c in LIT_CHARS:
                cand = self.lit + c
                ok = _lit_prefix_ok(cand) if cand[0] in "tfn" else _num_prefix_ok(cand)
                if not ok:
                    return self._fail()
                self.lit = cand
                return True
            complete = (self.lit in LITERALS) if self.lit[0] in "tfn" else _num_complete(self.lit)
            if not complete:
                return self._fail()
            self.lit = None
            self._value_done()
        if c in WS:
            return True
        st = self.state
        if st == "DONE":
            return self._fail()
        if st in ("VALUE", "VALUE_OR_END"):
            if c == '"':
                self.in_str, self.is_key = True, False
            elif c == "{":
                self.stack.append("{")
                self.state = "KEY_OR_END"
            elif c == "[":
                self.stack.append("[")
                self.state = "VALUE_OR_END"
            elif c == "]" and st == "VALUE_OR_END":
                self.stack.pop()
                self._value_done()
            elif c in "-0123456789tfn":
                self.lit = c
            else:
                return self._fail()
            return True
        if st == "KEY_OR_END":
            if c == '"':
                self.in_str, self.is_key = True, True
            elif c == "}":
                self.stack.pop()
                self._value_done()
            else:
                return self._fail()
            return True
        if st == "KEY":
            if c == '"':
                self.in_str, self.is_key = True, True
                return True
            return self._fail()
        if st == "COLON":
            if c == ":":
                self.state = "VALUE"
                return True
            return self._fail()
        if st == "AFTER":
            top = self.stack[-1]
            if c == ",":
                self.state = "KEY" if top == "{" else "VALUE"
            elif c == "}" and top == "{":
                self.stack.pop()
                self._value_done()
            elif c == "]" and top == "[":
                self.stack.pop()
                self._value_done()
            else:
                return self._fail()
            return True
        return self._fail()

    def prefix_ok(self) -> bool:
        return not self.dead

    def complete(self) -> bool:
        if self.dead or self.in_str:
            return False
        if self.lit is not None:
            if self.stack:
                return False
            return (self.lit in LITERALS) if self.lit[0] in "tfn" else _num_complete(self.lit)
        return self.state == "DONE"


def json_prefix_ok(text: str) -> bool:
    v = JsonPrefix()
    return all(v.feed(c) for c in text) and v.prefix_ok()


def json_complete(text: str) -> bool:
    v = JsonPrefix()
    return all(v.feed(c) for c in text) and v.complete()


# ---- validator tests -----------------------------------------------------------------

@pytest.mark.parametrize("doc", [
    '{"a": 1}', "[]", "{}", '"s"', "0", "-12.5e+3", "true", "false", "null",
    '{"a": [1, 2, {"b": null}], "c": "x\\"y\\u00e9"}', "  [ 1 ,\n 2 ]  ",
])
def test_valid_documents_are_complete(doc):
    assert json_complete(doc)
    json.loads(doc)


@pytest.mark.parametrize("prefix", ['{', '{"a', '{"a":', '[1,', '"abc', '-', '1.', '1e', 'tr', 'nu',
                                    'nul'])
def test_incomplete_prefixes_are_prefix_ok_but_not_complete(prefix):
    assert json_prefix_ok(prefix)
    assert not json_complete(prefix)


@pytest.mark.parametrize("bad", ['{a:1}', '{"a" 1}', '[1,]', '{"a":1,}', '01', 'tru e',
                                 '"\\x"', '"\x01"', '{"a":1}}', '1 2', 'nulx', '-.'])
def test_invalid_text_is_rejected_as_prefix(bad):
    assert not json_prefix_ok(bad)


def test_numbers_follow_json_grammar():
    assert json_complete("-0") and json_complete("1.25") and json_complete("2E-7")
    assert not json_prefix_ok("01") and not json_prefix_ok("1..")


def test_unicode_escape_needs_four_hex_digits():
    assert json_complete('"\\u00AF"')
    assert not json_prefix_ok('"\\u00G')


def test_object_key_must_be_string():
    assert not json_prefix_ok("{1")


def test_empty_array_and_object_close_correctly():
    assert json_complete("[[], {}, [[]]]")
    assert not json_prefix_ok("[}")


# ---- differential test against json.loads ------------------------------------------------

def _random_value(rng, depth=0):
    kind = rng.random()
    if depth > 2 or kind < 0.4:
        choice = rng.randrange(5)
        if choice == 0:
            return rng.randint(-10_000, 10_000)
        if choice == 1:
            return round(rng.uniform(-1000, 1000), 3)
        if choice == 2:
            return rng.choice([True, False, None])
        return "".join(rng.choice('ab "\\\n\té9') for _ in range(rng.randint(0, 6)))
    if kind < 0.7:
        return [_random_value(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    return {f"k{i}": _random_value(rng, depth + 1) for i in range(rng.randint(0, 3))}


def test_generated_documents_are_complete_and_json_loads_agrees():
    rng = random.Random(117)
    for _ in range(300):
        doc = json.dumps(_random_value(rng))
        assert json_complete(doc), doc
        json.loads(doc)   # raises if the document is not valid JSON


def test_mutated_documents_agree_with_json_loads():
    rng = random.Random(118)
    alphabet = '{}[],:"\\ 0123456789.-+eEtrufalsn\t'
    checked = 0
    for _ in range(400):
        text = list(json.dumps(_random_value(rng)))
        for _ in range(rng.randint(1, 3)):
            op = rng.random()
            if op < 0.4 and text:
                del text[rng.randrange(len(text))]
            elif op < 0.8:
                text.insert(rng.randint(0, len(text)), rng.choice(alphabet))
            elif text:
                text[rng.randrange(len(text))] = rng.choice(alphabet)
        s = "".join(text)
        try:
            json.loads(s)
            valid = True
        except json.JSONDecodeError:
            valid = False
        assert json_complete(s) == valid, repr(s)
        checked += 1
    assert checked == 400


# ---- constrained decoding ---------------------------------------------------------------------

DOC_TOKENS = ['{"', '": ', ', "', '"}', '[', ']', ': ', ', ', 'true', 'false', 'null',
              '0', '1', '2', '3', '-', '.', 'e', '"', '\\', ' ', 'a', 'b', 'c', 'x', 'y',
              '{', '}', ':', ',']


def constrained_json(seed: int, budget: int = 600):
    vocab = sorted(set(DOC_TOKENS)) + ["<eos>"]
    eos = vocab.index("<eos>")
    rng = np.random.default_rng(seed)

    def accepts_prefix(s):
        return s == "" or (s[0] == "{" and json_prefix_ok(s))

    def is_complete(s):
        return json_complete(s) and s[:1] == "{"

    def step(ids):
        return rng.standard_normal(len(vocab))

    _, text = gm.constrained_greedy_decode(step, vocab, accepts_prefix, is_complete, eos,
                                           budget)
    # EOS is only emitted at a complete state, so a finished decode is a complete document.
    return text, is_complete(text)


SEEDS = list(range(40))


@pytest.fixture(scope="module")
def decodes():
    return [constrained_json(s) for s in SEEDS]


def test_every_finished_output_is_valid_json(decodes):
    finished = [t for t, done in decodes if done]
    assert finished, "no decode finished within budget"
    for t in finished:
        json.loads(t)


def test_every_output_stays_a_valid_prefix(decodes):
    for t, _ in decodes:
        assert t == "" or json_prefix_ok(t), t


def test_finish_rate_is_reported(decodes):
    rate = sum(1 for _, d in decodes if d) / len(decodes)
    print(f"\nJSON finish rate within budget: {rate:.2%} over {len(decodes)} seeds")
    assert rate > 0.0


def test_constrained_decode_is_deterministic():
    assert constrained_json(3) == constrained_json(3)


def test_decoded_output_starts_with_object():
    for t, done in (constrained_json(s) for s in range(5)):
        assert t == "" or t[0] == "{"


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", "-s", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-117-R2 PASS")
    raise SystemExit(code)
