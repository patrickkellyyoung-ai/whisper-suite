"""Tests for Unified NativeModelSession Lifecycle (ATLAS3-069-R2)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from atlas.native.runtime.model_session import NativeModelSession


def test_session_load_step_fork_reset_unload():
    sess = NativeModelSession("phi-4-q6k").load()
    assert sess.loaded is True
    sess.step(10)
    sess.step(20)
    assert sess.tokens == [10, 20]

    forked = sess.fork()
    assert forked.session_id != sess.session_id
    assert forked.tokens == [10, 20]
    forked.step(30)
    assert sess.tokens == [10, 20], "Parent session must remain isolated from fork"
    assert forked.tokens == [10, 20, 30]

    sess.reset()
    assert sess.tokens == []

    sess.unload()
    assert sess.loaded is False


if __name__ == "__main__":
    test_session_load_step_fork_reset_unload()
    print("ATLAS3-069-R2_PASS: all model_session tests passed")
