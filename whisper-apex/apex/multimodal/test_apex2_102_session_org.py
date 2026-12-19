"""Check actual persisted APEX session search, folder and pin semantics."""
import pytest

from session_org import SessionDirectory


def test_pinned_sessions_sort_first_and_tags_filter_exactly(tmp_path):
    database = tmp_path / "sessions.db"
    sessions = SessionDirectory(database)
    sessions.save("a", "Alpha review", tags=["doc"], folder="Personal")
    sessions.save("z", "Zeta review", tags=["DOC", "doc", "Release"], folder="Studio/Docs", pinned=True)
    sessions.save("s", "Second review", tags=["docs"], folder="Studio/Docs")
    reopened = SessionDirectory(database)
    assert [entry.id for entry in reopened.search("review", tag="Doc")] == ["z", "a"]
    assert [entry.id for entry in reopened.search("release", folder="studio/docs", pinned_only=True)] == ["z"]
    assert reopened.search("zeta")[0].tags == ("doc", "release")
    assert [entry.id for entry in reopened.search(folder="")] == []


def test_move_and_unpin_replace_previous_metadata(tmp_path):
    sessions = SessionDirectory(tmp_path / "sessions.db")
    sessions.save("a", "Old session", folder="Archive", tags=["old"], pinned=True)
    sessions.save("a", "New session", folder="Active", tags=["new"], pinned=False)
    assert not sessions.search(folder="Archive")
    assert not sessions.search(pinned_only=True)
    assert [entry.id for entry in sessions.search("new", folder="Active", tag="new")] == ["a"]
    with pytest.raises(ValueError, match="logical name"):
        sessions.save("a", "Not stored", folder="Active/../Other")
    assert sessions.search()[0].title == "New session"
