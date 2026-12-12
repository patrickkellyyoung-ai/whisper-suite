"""Tests for unified diff preview & approval gate (APEX-059)."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.coding.diff_preview import DiffApprovalGate


def test_inspect_and_reject_protected_or_large_diffs() -> None:
    gate = DiffApprovalGate(large_change_threshold=4)

    # Small normal edit auto-approves
    small = gate.preview("src/main.py", "a = 1\n", "a = 2\n")
    assert "+a = 2" in small.unified_diff
    assert "-a = 1" in small.unified_diff
    assert not small.requires_confirmation
    assert gate.evaluate(small).approved is True

    # Protected file requires confirmation and can be rejected
    env_diff = gate.preview("config/.env", "SECRET=1\n", "SECRET=2\n")
    assert env_diff.is_protected is True
    assert env_diff.requires_confirmation is True
    rejected = gate.evaluate(env_diff, confirm_cb=lambda _p: False)
    assert rejected.approved is False
    assert "rejected" in rejected.reason

    # Large change requires confirmation and can be approved after inspection
    before = "line\n" * 5
    after = "changed\n" * 5
    large = gate.preview("src/big.py", before, after)
    assert large.total_changed_lines >= 4
    assert large.requires_confirmation is True
    assert gate.evaluate(large, confirm_cb=lambda p: p.added_lines == 5).approved is True
