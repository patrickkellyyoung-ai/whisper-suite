import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.diff_lib import json_diff, unified


def test_unified_keeps_context_and_marks_changes():
    text = unified("one\ntwo\nthree\n", "one\ntwo\nfour\n", name="note.txt")
    assert text.startswith("--- note.txt\n+++ note.txt\n")
    assert "-three" in text
    assert "+four" in text
    assert " one" in text


def test_json_diff_names_nested_changes():
    changes = json_diff(
        {"user": {"name": "Ada", "tags": ["a"]}},
        {"user": {"name": "Ada", "tags": ["a", "b"]}},
    )
    assert [(c.path, c.kind) for c in changes] == [("$.user.tags[1]", "add")]
    assert changes[0].right == "b"


def test_equal_documents_have_no_json_changes():
    assert json_diff({"a": [1, {"b": 2}]}, {"a": [1, {"b": 2}]}) == []
