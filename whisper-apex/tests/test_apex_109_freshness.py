"""Tests for repository knowledge freshness checker (APEX-109)."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.memory.freshness import FreshnessChecker


def test_freshness_checker_detects_stale_missing_and_untracked(tmp_path: Path) -> None:
    (tmp_path / "mod1.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "mod2.py").write_text("y = 2\n", encoding="utf-8")

    checker = FreshnessChecker(tmp_path)
    records = checker.snapshot_records(["mod1.py", "mod2.py"])

    clean = checker.check(records, scan_extensions=[".py"])
    assert clean.is_clean is True
    assert clean.stale_ratio == 0.0

    (tmp_path / "mod1.py").write_text("x = 999\n", encoding="utf-8")
    (tmp_path / "mod2.py").unlink()
    (tmp_path / "mod3.py").write_text("z = 3\n", encoding="utf-8")

    dirty = checker.check(records, scan_extensions=[".py"])
    assert dirty.is_clean is False
    assert dirty.stale == ["mod1.py"]
    assert dirty.missing == ["mod2.py"]
    assert dirty.untracked == ["mod3.py"]
    assert dirty.stale_ratio == 1.0
