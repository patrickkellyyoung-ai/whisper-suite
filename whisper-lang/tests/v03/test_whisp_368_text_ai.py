"""Actual text windows, lossless reconstruction, and standalone language imports."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.stdlib import text_ai
from whisper_lang.stdlib.data_formats import from_value
from whisper_lang.vm.values import Int, Str


def good(result):
    assert result.ok, result
    return from_value(result.value)


def test_exact_windows_and_unicode_offsets():
    source = "\u03bb\U0001f600abcdef"
    windows = good(text_ai.chunks(Str(source), Int(4), Int(1), "character"))
    assert [(row["start"], row["end"], row["text"]) for row in windows] == [
        (0, 4, source[0:4]), (3, 7, source[3:7]), (6, 8, source[6:8])]
    assert good(text_ai.split(source, 4, 1, "character")) == [row["text"] for row in windows]


def test_word_and_paragraph_boundaries_preserve_separators():
    assert good(text_ai.split("alpha beta gamma", 11, 0)) == ["alpha beta ", "gamma"]
    assert good(text_ai.split("abc\r\n\r\ndefghijk", 10, 0, "paragraph")) == ["abc\r\n\r\n", "defghijk"]
    assert good(text_ai.split("abcdefghijkl", 5, 0, "word")) == ["abcde", "fghij", "kl"]


def test_reconstruction_coverage_progress_and_overlap_across_boundary_modes():
    sources = ["", " ", "\r\n\r\n", "a b\tc\n\nlongword0123456789\nz", "\U0001f600a\u0301 \u4e2d\u6587"]
    for source in sources:
        for boundary in ("word", "paragraph", "character"):
            for size in (1, 3, 7):
                for overlap in (0, size - 1):
                    records = good(text_ai.chunks(source, size, overlap, boundary))
                    assert len(records) <= len(source)
                    if not source:
                        assert records == []
                        continue
                    restored = records[0]["text"]
                    for i, record in enumerate(records):
                        assert record["index"] == i
                        assert record["text"] == source[record["start"]:record["end"]]
                        assert 0 < record["end"] - record["start"] <= size
                        if i:
                            previous = records[i - 1]
                            assert record["start"] == previous["end"] - overlap
                            assert record["start"] > previous["start"]
                            restored += record["text"][overlap:]
                    assert restored == source and records[-1]["end"] == len(source)


def test_invalid_options_are_explicit_errors_even_for_empty_input():
    for args in [(None, 5, 1), ("x", 0, 0), ("", 4, 4), ("x", 4, -1),
                 ("x", True, 0), ("x", 4, True), ("x", 4.0, 0)]:
        result = text_ai.chunks(*args)
        assert not result.ok and from_value(result.value)["message"]
    assert not text_ai.split("x", 5, 0, "tokens").ok


def test_whisper_source_calls_registered_splitter_without_ide():
    from whisper_lang.stdlib.registry import StdlibRegistry
    from whisper_lang.vm.interpreter import run_source
    assert set(StdlibRegistry().exports("text_ai")) == {"chunks", "split"}
    source = '''
fn main():
    import text_ai
    let result = text_ai.split("abcdefgh", 4, 1, "character")
    return len(result.value.items)
'''
    assert run_source(source) == 3
