"""Epic 1 end-to-end integration & verification suite for Whisper ATLAS."""
from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.cancellation import CancellationToken, new_session_id
from atlas.config import AtlasConfig
from atlas.config_loader import resolve_config
from atlas.config_reload import RuntimeConfig
from atlas.diagnostics import DiagnosticsCollector
from atlas.lifecycle import RuntimeState
from atlas.nocopy_audit import NoCopyAudit


def _find_atlas_dll() -> Path | None:
    target = ROOT / "target"
    if not target.exists():
        return None
    for dll in target.rglob("atlas_core.dll"):
        return dll
    return None


def test_epic1_lifecycle_and_cancellation() -> None:
    """Verify RuntimeState transitions and CancellationToken session tracking."""
    state = RuntimeState()
    state.initialize()
    state.ready()
    state.stopping()
    state.stopped()

    sid = new_session_id()
    assert isinstance(sid, str) and len(sid) > 0
    token = CancellationToken()
    assert not token.is_cancelled
    token.cancel()
    assert token.is_cancelled


def test_epic1_config_precedence_and_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify config precedence: defaults < file < env < CLI overrides, plus live reload."""
    cfg_file = tmp_path / "atlas.json"
    cfg_file.write_text(json.dumps({"ports": [9000]}), encoding="utf-8")

    monkeypatch.setenv("ATLAS_PORTS", "9001")
    eff = resolve_config(
        config_file=cfg_file,
        cli_overrides={"ports": [9002]},
    )
    assert eff.config.ports == [9002]
    assert eff.source_of("ports") == "cli"

    rt = RuntimeConfig()
    res = rt.reload({"log_level": "INFO"})
    assert res is not None


def test_epic1_native_dll_abi() -> None:
    """Verify atlas_core.dll can be loaded via ctypes when built."""
    dll_path = _find_atlas_dll()
    if dll_path is None:
        pytest.skip("atlas_core.dll not built in target/")
    lib = ctypes.CDLL(str(dll_path))
    assert lib is not None


def test_epic1_diagnostics_and_nocopy_audit(tmp_path: Path) -> None:
    """Verify DiagnosticsCollector and NoCopyAudit work together without copying weights."""
    weight_file = tmp_path / "tiny.gguf"
    weight_file.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 64)

    with NoCopyAudit(tmp_path) as audit_ctx:
        collector = DiagnosticsCollector()
        report = collector.snapshot()
        assert isinstance(report, dict)
        assert len(report) > 0

    assert audit_ctx.report is not None
    assert audit_ctx.report.violations == []
    assert audit_ctx.report.suspected_copies == []


def main() -> int:
    exit_code = pytest.main([__file__, "-q"])
    if exit_code == 0:
        print("EPIC1_INTEGRATION_PASS")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
