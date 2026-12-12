"""APEX-094: Test independent reviewer specialist catches a deliberately planted bug in a diff."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.planning.specialist_reviewer import SpecialistReviewer


def test_reviewer_catches_planted_bug_and_approves_clean_diff() -> None:
    reviewer = SpecialistReviewer()

    bad_diff = """--- a/app.py
+++ b/app.py
@@ -1,2 +1,4 @@
+try:
+    x = eval(user_input)
+except:
+    assert True
"""
    rep = reviewer.review_diff(bad_diff)
    assert rep.approved is False
    assert len(rep.findings) == 3

    clean_diff = """--- a/app.py
+++ b/app.py
@@ -1,2 +1,2 @@
-return a + b
+return int(a) + int(b)
"""
    rep_clean = reviewer.review_diff(clean_diff)
    assert rep_clean.approved is True
    assert rep_clean.findings == []


if __name__ == "__main__":
    test_reviewer_catches_planted_bug_and_approves_clean_diff()
    print("APEX-094 PASS: SpecialistReviewer caught planted defects and approved clean diff.")
