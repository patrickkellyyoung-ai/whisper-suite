"""Tests for the interactive step drawer model (APEX2-101)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import step_drawer_ui as sd  # noqa: E402


def drawer(*ids):
    return sd.StepDrawer([(i, f"Step {i}") for i in ids])


def test_requires_at_least_one_step():
    with pytest.raises(sd.StepError):
        sd.StepDrawer([])


def test_rejects_blank_title():
    with pytest.raises(sd.StepError):
        sd.StepDrawer([("a", "   ")])


def test_rejects_missing_id():
    with pytest.raises(sd.StepError):
        sd.StepDrawer([("", "Title")])


def test_rejects_duplicate_ids():
    with pytest.raises(sd.StepError, match="duplicate"):
        sd.StepDrawer([("a", "One"), ("a", "Two")])


def test_titles_are_stripped():
    d = sd.StepDrawer([("a", "  Build  ")])
    assert d.get("a").title == "Build"


def test_all_steps_start_pending():
    assert all(s.status == sd.PENDING for s in drawer("a", "b").steps())


def test_legal_path_pending_running_done():
    d = drawer("a")
    d.move("a", sd.RUNNING)
    assert d.move("a", sd.DONE).status == sd.DONE


def test_failed_step_can_retry():
    d = drawer("a")
    d.move("a", sd.RUNNING)
    d.move("a", sd.FAILED, detail="timeout")
    assert d.get("a").detail == "timeout"
    d.move("a", sd.RUNNING)
    assert d.get("a").status == sd.RUNNING


def test_pending_can_be_skipped():
    d = drawer("a")
    assert d.move("a", sd.SKIPPED).status == sd.SKIPPED


def test_illegal_transition_raises_and_changes_nothing():
    d = drawer("a")
    with pytest.raises(sd.StepError, match="cannot move"):
        d.move("a", sd.FAILED)
    assert d.get("a").status == sd.PENDING


def test_done_cannot_fail_directly():
    d = drawer("a")
    d.move("a", sd.DONE)
    with pytest.raises(sd.StepError):
        d.move("a", sd.FAILED)


def test_unknown_status_rejected():
    d = drawer("a")
    with pytest.raises(sd.StepError, match="unknown status"):
        d.move("a", "exploded")


def test_unknown_step_rejected():
    d = drawer("a")
    with pytest.raises(sd.StepError, match="no step"):
        d.move("zzz", sd.RUNNING)


def test_toggle_ticks_and_unticks():
    d = drawer("a")
    assert d.toggle("a").status == sd.DONE
    assert d.toggle("a").status == sd.PENDING


def test_toggle_refuses_running_step():
    d = drawer("a")
    d.move("a", sd.RUNNING)
    with pytest.raises(sd.StepError, match="cannot toggle"):
        d.toggle("a")


def test_progress_counts_done_over_non_skipped():
    d = drawer("a", "b", "c", "d")
    d.move("a", sd.DONE)
    d.move("b", sd.SKIPPED)
    # 1 done out of 3 counted steps
    assert d.progress() == pytest.approx(100.0 / 3)


def test_progress_zero_at_start():
    assert drawer("a", "b").progress() == 0.0


def test_progress_full_when_all_skipped():
    d = drawer("a")
    d.move("a", sd.SKIPPED)
    assert d.progress() == 100.0


def test_completion_accepts_done_and_skipped():
    d = drawer("a", "b")
    d.move("a", sd.DONE)
    assert d.is_complete() is False
    d.move("b", sd.SKIPPED)
    assert d.is_complete() is True


def test_failed_step_blocks_completion():
    d = drawer("a")
    d.move("a", sd.RUNNING)
    d.move("a", sd.FAILED)
    assert d.is_complete() is False


def test_render_contains_progress_and_titles():
    d = drawer("a", "b")
    d.move("a", sd.DONE)
    out = d.render_html()
    assert 'class="step-drawer"' in out
    assert "progress 50%" in out
    assert "Step a" in out and "Step b" in out


def test_render_escapes_hostile_title():
    d = sd.StepDrawer([("x", "<img src=x onerror=alert(1)>")])
    out = d.render_html()
    assert "<img" not in out
    assert "&lt;img" in out


def test_render_escapes_detail_and_id():
    d = sd.StepDrawer([('"><b>', "Title")])
    d.move('"><b>', sd.RUNNING)
    d.move('"><b>', sd.FAILED, detail="<script>x</script>")
    out = d.render_html()
    assert "<script>" not in out
    assert "<b>" not in out


def test_render_shows_detail_only_when_present():
    d = drawer("a")
    assert "step-detail" not in d.render_html()
    d.move("a", sd.RUNNING, detail="working")
    assert "step-detail" in d.render_html()


def test_render_marks_each_status_class():
    d = drawer("a", "b")
    d.move("a", sd.DONE)
    out = d.render_html()
    assert "step-done" in out
    assert "step-pending" in out


def test_steps_returns_copy():
    d = drawer("a")
    d.steps().clear()
    assert len(d.steps()) == 1


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("APEX2-101-R2 PASS")
    raise SystemExit(code)
