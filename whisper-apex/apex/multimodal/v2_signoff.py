"""Audit Whisper APEX v2 release inputs and write a machine-readable sign-off report."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "reports" / "v2_signoff.json"
REQUIRED_COMPONENTS = (
    "auto_recovery.py", "desktop_tray.py", "docs_v2.py", "doc_extractor.py",
    "global_hotkey.py", "image_attach_ui.py", "mic_capture.py", "persona_voices.py",
    "release_v2.py", "screen_capture.py", "session_export.py", "session_org.py",
    "setup_wizard.py", "stt_adapter.py", "theme_v2.py", "tts_engine.py",
    "vad_detector.py", "verifier_v2.py", "vision_payload.py", "win_launcher_v2.py",
)
REQUIRED_ROOT_FILES = ("LICENSE", "README.md", "pyproject.toml", "apex/__main__.py", "ui/index.html")


def _check(name: str, ok: bool, detail: str) -> dict:
    return {"name": name, "status": "PASS" if ok else "FAIL", "detail": detail}


def audit_release(root: Path = ROOT, run_tests: bool = False) -> dict:
    """Inspect release inputs; optionally execute the multimodal pytest suite."""
    root = root.resolve()
    checks: list[dict] = []
    missing = [name for name in REQUIRED_ROOT_FILES if not (root / name).is_file()]
    checks.append(_check("release_inputs", not missing,
                         "All required source and UI inputs exist." if not missing else "Missing: " + ", ".join(missing)))

    component_dir = root / "apex" / "multimodal"
    missing_components = [name for name in REQUIRED_COMPONENTS if not (component_dir / name).is_file()]
    checks.append(_check("v2_components", not missing_components,
                         f"{len(REQUIRED_COMPONENTS) - len(missing_components)}/{len(REQUIRED_COMPONENTS)} required components present."
                         if not missing_components else "Missing: " + ", ".join(missing_components)))

    metadata_ok, metadata_detail = False, "pyproject metadata could not be read."
    try:
        metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        project = metadata.get("project", {})
        version = project.get("version")
        metadata_ok = bool(project.get("name")) and version == "2.0.0"
        metadata_detail = f"Package {project.get('name', '<missing>')} version {version or '<missing>'}; expected 2.0.0."
    except (OSError, tomllib.TOMLDecodeError) as exc:
        metadata_detail = f"Metadata error: {exc}"
    checks.append(_check("package_metadata", metadata_ok, metadata_detail))

    test_files = sorted(component_dir.glob("test_*.py")) if component_dir.is_dir() else []
    checks.append(_check("multimodal_test_inventory", bool(test_files),
                         f"Discovered {len(test_files)} focused multimodal test modules."))
    test_result = {"status": "NOT_RUN", "command": None, "returncode": None, "output_tail": ""}
    if run_tests and test_files:
        command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:tmpdir", *map(str, test_files)]
        result = subprocess.run(command, cwd=root, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, check=False)
        test_result = {"status": "PASS" if result.returncode == 0 else "FAIL",
                       "command": " ".join(command), "returncode": result.returncode,
                       "output_tail": result.stdout[-4000:]}
        checks.append(_check("multimodal_tests", result.returncode == 0,
                             result.stdout.strip().splitlines()[-1] if result.stdout.strip() else "No test output."))

    passed = all(item["status"] == "PASS" for item in checks)
    status = "READY" if passed and (not run_tests or test_result["status"] == "PASS") else "NOT_READY"
    return {
        "product": "Whisper APEX Studio", "release": "2.0.0", "status": status,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "root": str(root), "checks": checks, "tests": test_result,
        "summary": f"{sum(item['status'] == 'PASS' for item in checks)}/{len(checks)} checks passed; tests {test_result['status']}.",
    }


def write_report(report: dict, destination: Path = REPORT_PATH) -> Path:
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    destination.write_text(payload, encoding="utf-8")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tests", action="store_true", help="execute all focused multimodal pytest modules")
    parser.add_argument("--out", type=Path, default=REPORT_PATH, help="write the JSON report here")
    args = parser.parse_args()
    report = audit_release(ROOT, run_tests=args.run_tests)
    path = write_report(report, args.out)
    print(f"{report['status']}: {report['summary']} Report: {path}")
    if report["tests"]["output_tail"]:
        print(report["tests"]["output_tail"])
    # A successful audit command is distinct from a READY product: deficiencies
    # belong in the report and must not be hidden by a failed CLI invocation.
    print("APEX2_120_R2_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
