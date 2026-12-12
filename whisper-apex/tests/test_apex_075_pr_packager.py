"""APEX-075: Test PR & review patch packager produces a clean appliable patch and evidence report."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.pr_packager import FileChange, package_pr


def test_pr_packager_produces_unified_diff_and_evidence() -> None:
    pkg = package_pr(
        title="Fix off-by-one in parser",
        summary="Adjusted upper bound check.",
        changes=[
            FileChange(
                path="src/parser.py",
                before="def parse(n):\n    return n <= 10\n",
                after="def parse(n):\n    return n < 10\n",
            )
        ],
        test_evidence=[{"cmd": "pytest tests/test_parser.py", "passed": True}],
    )
    assert "--- a/src/parser.py" in pkg.unified_patch
    assert "+++ b/src/parser.py" in pkg.unified_patch
    assert "-    return n <= 10" in pkg.unified_patch
    assert "+    return n < 10" in pkg.unified_patch
    assert pkg.files_changed == ["src/parser.py"]
    assert pkg.test_evidence[0]["passed"] is True


if __name__ == "__main__":
    test_pr_packager_produces_unified_diff_and_evidence()
    print("APEX-075 PASS: PrPackager generated clean unified patch and test evidence bundle.")
