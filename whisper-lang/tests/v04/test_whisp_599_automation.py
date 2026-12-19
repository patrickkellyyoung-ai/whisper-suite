"""Execute the cookbook's actual recipes and verify their owned artifacts."""
from pathlib import Path
import re
import subprocess
import sys
import os

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCUMENT = ROOT / "docs" / "AUTOMATION.md"


@pytest.mark.parametrize("index", range(6))
def test_each_documented_recipe_executes(index, tmp_path):
    recipes = re.findall(r"```python\s*\n(.*?)```", DOCUMENT.read_text(encoding="utf-8"), re.DOTALL)
    assert len(recipes) == 6, "Keep executable recipe coverage synchronized with the document"
    env = dict(os.environ, WHISPER_WORKDIR=str(tmp_path))
    run = subprocess.run([sys.executable, "-c", recipes[index]], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=10, check=True)
    assert run.stdout.strip()
    if index == 0:
        assert not (tmp_path / "preview-report.txt").exists()
    if index == 2:
        assert (tmp_path / "cookbook.instance.lock").exists()
    if index == 3:
        assert (tmp_path / "cookbook.events.sqlite").stat().st_size > 0


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-599 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
