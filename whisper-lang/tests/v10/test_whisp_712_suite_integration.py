"""WHISP-712: Whisper Suite integration hook (ATLAS + APEX + WHISPER LANG).

Builds throwaway component trees, then checks discovery, version
probing, entry-point detection, readiness, manifest validation, atomic
writing and the CLI contract.

Run: python tests/v10/test_whisp_712_suite_integration.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "integrate_whisper_suite", ROOT / "scripts" / "integrate_whisper_suite.py")
suite = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = suite  # dataclasses resolve annotations via sys.modules
_SPEC.loader.exec_module(suite)  # noqa: E402


def _component(base: Path, kind: str) -> Path:
    root = base / kind
    root.mkdir(parents=True)
    if kind == "whisper":
        (root / "whisper_lang").mkdir()
        (root / "whisper.toml").write_text(
            '[package]\nname = "whisper"\nversion = "1.0.0"\nentry = "main.wh"\n',
            encoding="utf-8")
        (root / "whisper_lang" / "cli").mkdir()
        (root / "whisper_lang" / "cli" / "main.py").write_text("print(1)\n", encoding="utf-8")
        (root / "Cargo.toml").write_text('[package]\nname = "whisper"\nversion = "0.9.0"\n',
                                         encoding="utf-8")
    elif kind == "atlas":
        (root / "agora_ledger.py").write_text("LEDGER = True\n", encoding="utf-8")
        (root / "pyproject.toml").write_text(
            '[project]\nname = "atlas"\nversion = "0.9.1"\n', encoding="utf-8")
        (root / "runner_cli.py").write_text("print(1)\n", encoding="utf-8")
    elif kind == "apex":
        (root / "apex_manifest.json").write_text('{"name": "apex"}', encoding="utf-8")
        (root / "package.json").write_text('{"name": "apex", "version": "2.3.4"}',
                                           encoding="utf-8")
        (root / "apex_cli.py").write_text("print(1)\n", encoding="utf-8")
    return root


def test_discovery_finds_all_three_components():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for kind in ("whisper", "atlas", "apex"):
            _component(base, kind)
        statuses = suite.discover(search_from=base)
        assert set(statuses) == {"whisper", "atlas", "apex"}
        assert all(status.present for status in statuses.values())
        assert statuses["whisper"].version == "1.0.0"
        assert statuses["atlas"].version == "0.9.1"
        assert statuses["apex"].version == "2.3.4"
        assert statuses["whisper"].entry_points == ["whisper_lang/cli/main.py"]
        assert "runner_cli.py" in statuses["atlas"].entry_points
        assert all(status.ok for status in statuses.values())


def test_discovery_reports_missing_required_component():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        _component(base, "whisper")
        statuses = suite.discover(search_from=base)
        assert statuses["whisper"].present
        assert not statuses["atlas"].present
        assert statuses["atlas"].issues
        manifest = suite.build_manifest(statuses, "1.0.0")
        assert manifest["ready"] is False
        assert manifest["missing_required"] == ["apex", "atlas"]
        assert "NOT READY" in suite.format_summary(manifest)


def test_explicit_roots_are_used():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        weird = base / "somewhere" / "whisper-checkout"
        weird.mkdir(parents=True)
        (weird / "WHISPER_LANG_BLUEPRINT.md").write_text("blueprint", encoding="utf-8")
        (weird / "__init__.py").write_text('__version__ = "1.2.0"\n', encoding="utf-8")
        (weird / "whisper_lang").mkdir()
        (weird / "whisper_lang" / "__main__.py").write_text("print(1)\n", encoding="utf-8")
        statuses = suite.discover({"whisper": weird}, search_from=base)
        assert statuses["whisper"].present
        assert statuses["whisper"].version == "1.2.0"
        assert statuses["whisper"].entry_points == ["whisper_lang/__main__.py"]


def test_no_marker_means_absent():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        (base / "whisper").mkdir()   # name alone is not enough
        statuses = suite.discover(search_from=base)
        assert statuses["whisper"].present is False


def test_version_probing_does_not_execute_code():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = _component(base, "apex")
        (root / "apex_cli.py").write_text("raise SystemExit('must not run')\n",
                                          encoding="utf-8")
        (root / "package.json").write_text('{"name": "apex", "version": "9.9.9"}',
                                           encoding="utf-8")
        statuses = suite.discover(search_from=base)
        assert statuses["apex"].version == "9.9.9"


def test_missing_version_and_entry_point_are_issues():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        root = base / "atlas"
        root.mkdir()
        (root / "atlas_manifest.json").write_text("{}", encoding="utf-8")
        statuses = suite.discover(search_from=base)
        atlas = statuses["atlas"]
        assert atlas.present
        assert not atlas.ok
        assert len(atlas.issues) == 2


def test_manifest_shape_links_and_determinism():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for kind in ("whisper", "atlas", "apex"):
            _component(base, kind)
        first = suite.build_manifest(suite.discover(search_from=base), "1.0.0")
        second = suite.build_manifest(suite.discover(search_from=base), "1.0.0")
        assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
        assert list(first["components"]) == ["apex", "atlas", "whisper"]
        assert first["ready"] is True
        assert first["missing_required"] == []
        kinds = {(link["from"], link["to"], link["kind"]) for link in first["links"]}
        assert ("whisper", "atlas", "cli-tool") in kinds
        assert ("whisper", "apex", "build-target") in kinds
        assert ("apex", "atlas", "ledger") in kinds
        assert all(link["ready"] for link in first["links"])


def test_validate_manifest_accepts_and_rejects():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for kind in ("whisper", "atlas", "apex"):
            _component(base, kind)
        manifest = suite.build_manifest(suite.discover(search_from=base))
        assert suite.validate_manifest(manifest) == []
        broken = json.loads(json.dumps(manifest))
        broken["schema"] = 99
        broken["components"]["atlas"]["entry_points"] = "not-a-list"
        del broken["components"]["apex"]["version"]
        problems = suite.validate_manifest(broken)
        assert any("schema" in p for p in problems)
        assert any("entry_points" in p for p in problems)
        assert any("version" in p for p in problems)
        assert suite.validate_manifest({}) != []


def test_write_manifest_is_atomic_and_validated():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for kind in ("whisper", "atlas", "apex"):
            _component(base, kind)
        manifest = suite.build_manifest(suite.discover(search_from=base), "1.0.0")
        target = Path(tmp) / "nested" / "dir" / "suite.json"
        written = suite.write_manifest(manifest, target)
        assert written == target
        assert json.loads(target.read_text(encoding="utf-8"))["suite"] == "whisper-suite"
        assert not list(target.parent.glob("*.tmp"))
        try:
            suite.write_manifest({"suite": "nope"}, Path(tmp) / "bad.json")
        except suite.SuiteError:
            pass
        else:
            raise AssertionError("wrote an invalid manifest")


def test_cli_json_check_and_write_modes():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for kind in ("whisper", "atlas", "apex"):
            _component(base, kind)
        out = Path(tmp) / "suite.json"
        argv = ["--root", f"whisper={base / 'whisper'}",
                "--root", f"atlas={base / 'atlas'}",
                "--root", f"apex={base / 'apex'}",
                "--suite-version", "1.0.0", "--out", str(out)]
        assert suite.main(argv + ["--write"]) == 0
        assert out.is_file()
        assert suite.main(argv + ["--check"]) == 0
        empty = Path(tmp) / "empty"
        empty.mkdir()
        assert suite.main(["--search-from", str(empty), "--check"]) == 1
        assert suite.main(["--root", "malformed"]) == 2


def test_cli_json_output_is_parseable():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for kind in ("whisper", "atlas", "apex"):
            _component(base, kind)
        import io
        from contextlib import redirect_stdout
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = suite.main(["--search-from", str(base), "--json"])
        assert code == 0
        payload = json.loads(buffer.getvalue())
        assert payload["suite"] == "whisper-suite"
        assert payload["components"]["whisper"]["version"] == "1.0.0"


def test_summary_lists_states():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        _component(base, "whisper")
        manifest = suite.build_manifest(suite.discover(search_from=base))
        summary = suite.format_summary(manifest)
        assert "whisper" in summary and "OK" in summary
        assert "atlas" in summary and "MISSING" in summary
        assert "NOT READY" in summary


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for test in tests:
        test()
        print(f"  ok {test.__name__}")
    print(f"WHISP-712 PASS: suite integration hook ({len(tests)} tests)")
    print("WHISP712_SUITE_INTEGRATION_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
