"""Tests for the streaming reasoning-tag parser (WHISP-363).

The suite focuses on the property that matters in production: chunk
boundaries must never change the result.  Every partition of the input into
arbitrary chunk sizes must yield the exact same reasoning/answer text.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.think_parser import (  # noqa: E402
    ANSWER,
    PASS_TOKEN,
    REASONING,
    ParsedMessage,
    ReasoningFilter,
    Segment,
    ThinkParser,
    extract_reasoning,
    iter_chunks,
    parse,
    strip_reasoning,
)

OPEN = "<" + "think" + ">"
CLOSE = "</" + "think" + ">"


def feed_chunks(text, size):
    parser = ThinkParser()
    segments = list(parser.feed_all(iter_chunks(text, size)))
    return parser, segments


def joined(segments, kind):
    return "".join(s.text for s in segments if s.kind == kind)


# ---------------------------------------------------------------- segment type
def test_segment_rejects_unknown_kind():
    with pytest.raises(ValueError):
        Segment("thinking", "x")


def test_segment_requires_str_text():
    with pytest.raises(TypeError):
        Segment(ANSWER, 5)  # type: ignore[arg-type]


def test_segment_length():
    assert len(Segment(ANSWER, "abcd")) == 4


# ---------------------------------------------------------------- basic parses
def test_no_tags_is_all_answer():
    p = parse("plain answer only")
    assert p.answer == "plain answer only"
    assert p.reasoning == ""
    assert p.has_reasoning is False
    assert p.unterminated is False


def test_single_block_split():
    p = parse(OPEN + "thinking hard" + CLOSE + "final answer")
    assert p.reasoning == "thinking hard"
    assert p.answer == "final answer"
    assert [s.kind for s in p.segments] == [REASONING, ANSWER]


def test_multiple_blocks_accumulate_in_order():
    text = OPEN + "one" + CLOSE + "middle" + OPEN + "two" + CLOSE + "tail"
    p = parse(text)
    assert p.reasoning == "onetwo"
    assert p.answer == "middletail"
    assert [s.kind for s in p.segments] == [
        REASONING, ANSWER, REASONING, ANSWER,
    ]


def test_leading_reasoning_block_produces_no_empty_segment():
    p = parse(OPEN + "r" + CLOSE + "a")
    assert all(s.text for s in p.segments)
    assert len(p.segments) == 2


def test_answer_mode_close_tag_is_literal_text():
    text = "before" + CLOSE + "after"
    assert parse(text).answer == text


def test_nested_open_tag_inside_reasoning_is_literal():
    text = OPEN + "a" + OPEN + "b" + CLOSE + "answer"
    p = parse(text)
    assert p.reasoning == "a" + OPEN + "b"
    assert p.answer == "answer"


# ---------------------------------------------------------------- streaming
def test_chunk_boundary_invariance_exhaustive():
    text = OPEN + "reason here" + CLOSE + "answer here"
    baseline = parse(text)
    for size in range(1, len(text) + 1):
        _, segments = feed_chunks(text, size)
        assert joined(segments, REASONING) == baseline.reasoning, size
        assert joined(segments, ANSWER) == baseline.answer, size


def test_random_partitions_are_invariant():
    rng = random.Random(0x363)
    text = (
        "intro " + OPEN + "alpha beta gamma" + CLOSE + " visible one "
        + OPEN + "delta" + OPEN + "epsilon" + CLOSE + " visible two"
    )
    baseline = parse(text)
    for _ in range(40):
        chunks = []
        index = 0
        while index < len(text):
            step = rng.randint(1, 7)
            chunks.append(text[index:index + step])
            index += step
        parser = ThinkParser()
        segments = list(parser.feed_all(chunks))
        assert joined(segments, REASONING) == baseline.reasoning
        assert joined(segments, ANSWER) == baseline.answer


def test_no_text_lost_across_all_chunk_sizes():
    text = OPEN + "abc" + CLOSE + "def"
    stripped = text.replace(OPEN, "").replace(CLOSE, "")
    for size in range(1, 8):
        _, segments = feed_chunks(text, size)
        assert "".join(s.text for s in segments) == stripped


def test_partial_open_tag_is_held_then_resolved():
    parser = ThinkParser()
    assert parser.feed("hello <thi") == (Segment(ANSWER, "hello "),)
    assert parser.pending == "<thi"
    assert parser.feed("nk>deep") == (Segment(REASONING, "deep"),)
    assert parser.pending == ""


def test_partial_tag_at_flush_is_emitted_as_text():
    parser = ThinkParser()
    emitted = list(parser.feed("answer </thi"))
    emitted.extend(parser.flush())
    assert "".join(s.text for s in emitted) == "answer </thi"
    assert all(s.kind == ANSWER for s in emitted)
    assert parser.unterminated is False


def test_tag_split_across_three_chunks():
    parser = ThinkParser()
    out = []
    out.extend(parser.feed("<thi"))
    out.extend(parser.feed("nk>rea"))
    out.extend(parser.feed("son</thi"))
    out.extend(parser.feed("nk>ok"))
    out.extend(parser.flush())
    assert joined(out, REASONING) == "reason"
    assert joined(out, ANSWER) == "ok"


def test_feed_empty_and_non_str():
    parser = ThinkParser()
    assert parser.feed("") == ()
    with pytest.raises(TypeError):
        parser.feed(None)  # type: ignore[arg-type]


def test_flush_is_idempotent():
    parser = ThinkParser()
    parser.feed(OPEN + "unfinished</thi")
    first = parser.flush()
    second = parser.flush()
    assert first == (Segment(REASONING, "</thi"),)
    assert second == ()
    assert parser.unterminated is True


def test_unterminated_reasoning_is_flagged_but_preserved():
    p = parse("text " + OPEN + "cut off mid thought")
    assert p.unterminated is True
    assert p.reasoning == "cut off mid thought"
    assert "cut off" in extract_reasoning("text " + OPEN + "cut off mid thought")


def test_to_message_requires_flush():
    parser = ThinkParser()
    parser.feed("partial <thi")
    with pytest.raises(RuntimeError):
        parser.to_message()


# ---------------------------------------------------------------- options
def test_case_insensitive_matching_preserves_original_bytes():
    p = parse("<THINK>Shout</THINK>quiet", case_sensitive=False)
    assert p.reasoning == "Shout"
    assert p.answer == "quiet"


def test_case_sensitive_default_treats_upper_as_text():
    text = "<THINK>Shout</THINK>quiet"
    p = parse(text)
    assert p.reasoning == ""
    assert p.answer == text


def test_custom_tags():
    p = parse("[r]hidden[/r]shown", open_tag="[r]", close_tag="[/r]")
    assert p.reasoning == "hidden"
    assert p.answer == "shown"


def test_empty_tag_rejected():
    with pytest.raises(ValueError):
        ThinkParser(open_tag="", close_tag=CLOSE)


# ---------------------------------------------------------------- filters
def test_reasoning_filter_forwards_only_answer():
    parser_filter = ReasoningFilter()
    out = "".join(parser_filter.feed(c) for c in iter_chunks(
        OPEN + "secret" + CLOSE + "public", 2
    ))
    out += parser_filter.flush()
    assert out == "public"
    assert parser_filter.reasoning_chars == 6
    assert parser_filter.unterminated is False


def test_reasoning_filter_placeholder_announced_once():
    display = ReasoningFilter(placeholder="[thinking]")
    out = display.feed(OPEN + "a" + CLOSE + "x" + OPEN + "b" + CLOSE + "y")
    out += display.flush()
    assert out == "[thinking]xy"


def test_reasoning_filter_flags_unterminated():
    display = ReasoningFilter()
    display.feed(OPEN + "never closed")
    assert display.flush() == ""
    assert display.unterminated is True


# ---------------------------------------------------------------- helpers
def test_strip_and_extract_helpers():
    text = OPEN + "  how  " + CLOSE + "  answer text  "
    assert strip_reasoning(text) == "answer text"
    assert extract_reasoning(text) == "how"


def test_iter_chunks_validates_size():
    list(iter_chunks("abc", 3))
    with pytest.raises(ValueError):
        list(iter_chunks("abc", 0))


def test_parsed_message_iteration_and_has_reasoning():
    p = parse(OPEN + "r" + CLOSE + "a")
    assert isinstance(p, ParsedMessage)
    assert list(p) == list(p.segments)
    assert p.has_reasoning is True


def test_unicode_payload_round_trip():
    text = OPEN + "思考中 🧠" + CLOSE + "答案 ✅"
    for size in (1, 2, 5, 100):
        _, segments = feed_chunks(text, size)
        assert joined(segments, REASONING) == "思考中 🧠"
        assert joined(segments, ANSWER) == "答案 ✅"


def test_module_runs_as_script():
    """The deliverable's main() must run and emit the pass token."""
    import subprocess

    proc = subprocess.run(
        [sys.executable, "-m", "whisper_lang.ai.think_parser"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert PASS_TOKEN in proc.stdout
    assert "42 is the answer" in proc.stdout
