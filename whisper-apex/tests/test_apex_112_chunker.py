import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.memory.chunker import ChunkIndex, chunk_text


def test_refs_are_stable_when_an_earlier_paragraph_is_inserted():
    base = "Keep me.\n\nAnd keep me too."
    before = {c.text: c.ref for c in chunk_text("doc", base)}
    after = {c.text: c.ref for c in chunk_text("doc", "Inserted.\n\n" + base)}
    assert before["Keep me."] == after["Keep me."]
    assert before["And keep me too."] == after["And keep me too."]


def test_identical_document_reindexes_to_the_same_refs():
    text = "One.\n\nTwo.\n\nOne."
    first = chunk_text("doc", text)
    second = chunk_text("doc", text)
    assert [c.ref for c in first] == [c.ref for c in second]
    assert first[0].ref != first[2].ref
    index = ChunkIndex()
    index.add(first)
    assert index.get(first[2].ref).index == 2


def test_long_paragraph_is_windowed_with_overlap():
    text = "abcdefghijklmnopqrstuvwxyz" * 4
    chunks = chunk_text("doc", text, size=20, overlap=5)
    assert len(chunks) > 1
    assert chunks[0].text[-5:] == chunks[1].text[:5]
