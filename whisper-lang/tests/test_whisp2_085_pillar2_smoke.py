"""WHISP2-085 integration tests for isolated Stage-2 compiler parity."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "whisper_lang" / "selfhost" / "pillar2_smoke.py"


def test_pillar2_runs_independent_whc2_parity_smoke():
    result = subprocess.run([sys.executable, str(SMOKE)], cwd=ROOT,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            check=False, timeout=20)
    assert result.returncode == 0, result.stdout
    assert '"stage1_stage2_fixtures": 4' in result.stdout
    assert '"matched_invalid_diagnostics": 4' in result.stdout
    assert result.stdout.strip().endswith("WHISP2_085_R2_OK")


def test_pillar2_smoke_checks_isolated_artifact_and_diagnostic_parity():
    source = SMOKE.read_text(encoding="utf-8")
    assert "exec(compile(artifact" in source
    assert "imports stage-1 code" in source
    assert "diagnostic mismatch" in source
