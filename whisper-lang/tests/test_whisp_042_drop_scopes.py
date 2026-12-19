"""WHISP-042: Test deterministic resource cleanup (drop scope) insertion."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.drop_scopes import DropScopePlanner


def test_drop_scopes_lifo_and_exactly_once() -> None:
    p = DropScopePlanner()
    p.enter_scope()
    p.register_owned("file_a")
    p.register_owned("file_b")
    p.enter_scope()
    p.register_owned("lock_c")
    p.mark_moved("file_a")  # moved out, must not be dropped

    # Error unwind drops lock_c then file_b (LIFO), skipping moved file_a
    drops = p.unwind_all(reason="error_unwind")
    assert [d.var_name for d in drops] == ["lock_c", "file_b"]
    assert all(d.reason == "error_unwind" for d in drops)


if __name__ == "__main__":
    test_drop_scopes_lifo_and_exactly_once()
    print("WHISP-042 PASS: DropScopePlanner inserted deterministic LIFO cleanup points.")
