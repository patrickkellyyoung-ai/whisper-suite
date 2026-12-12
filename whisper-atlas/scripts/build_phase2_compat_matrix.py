"""Generate an evidence-backed Phase 2 test matrix, not an inference-support claim.

Quant rows run each Rust quant module's tests. Architecture rows run the named
Python plugin/adapter suite. Missing, skipped, empty or failed suites are never
advertised as tested. Full model/quant/backend combinations remain unverified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER = "\n<!-- ATLAS PHASE 2 TEST MATRIX -->\n"
QUANTS = {
    "Q4_0": "q4_legacy", "Q5_0": "q5_legacy", "Q8_0": "ffi_quant",
    "Q2_K": "q2_k", "Q3_K": "q3_k", "Q4_K": "q4_k", "Q5_K": "q5_k", "Q6_K": "q6_k",
    "IQ4_XS": "iq4_xs", "IQ4_NL": "iq4_nl", "IQ3_S": "iq3_s",
    "IQ3_XXS": "iq3_xxs", "IQ2_S": "iq2_s", "IQ2_XS": "iq2_xs",
}
ARCHITECTURES = {
    "llama": "arch_llama_gguf", "llama-moe": "llama_moe",
    "qwen2": "arch_qwen2_gguf", "qwen2-moe": "qwen2_gguf",
    "qwen3": "arch_qwen35", "qwen35": "arch_qwen35",
    "qwen35-moe": "qwen_fine_moe", "qwen4exp": "qwen_fine_moe",
    "deepseek2": "arch_deepseek2", "gemma4": "arch_gemma4",
    "mistral3": "arch_mistral3", "gpt-oss": "arch_gpt_oss",
    "mellum2": "arch_mellum", "muse-glimmer": "arch_muse_glimmer",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Suite:
    kind: str
    name: str
    source: str
    selector: str
    implementation: str | None = None


def suites() -> list[Suite]:
    result = [Suite("quantization", name,
                    str(Path("atlas_core") / "src" / "quant" / f"{module}.rs"),
                    f"quant::{module}") for name, module in QUANTS.items()]
    result.extend(Suite(
        "architecture", name, str(Path("tests") / f"test_{module}.py"), "",
        str(Path("atlas") / ("arch" if module.startswith("arch_") else "moe") /
            f"{module.removeprefix('arch_')}.py"))
                  for name, module in ARCHITECTURES.items())
    return result


def run_suite(root: Path, suite: Suite, timeout: int = 90) -> dict:
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    source = root / suite.source
    entry = {"kind": suite.kind, "name": suite.name, "scope": "component test suite",
             "tested": False, "status": "UNVERIFIED", "source": suite.source}
    if not source.is_file():
        return {**entry, "reason": "component test source is missing"}
    required = [source] + ([root / suite.implementation] if suite.implementation else [])
    if any(not path.is_file() for path in required):
        return {**entry, "reason": "component implementation is missing"}
    source_hashes = {str(path.relative_to(root)): digest(path) for path in required}
    before = digest(source)
    with tempfile.TemporaryDirectory(prefix="atlas-phase2-") as directory:
        junit = Path(directory) / "junit.xml"
        if suite.kind == "quantization":
            command = ["cargo", "test", "--manifest-path", str(root / "Cargo.toml"),
                       "--lib", suite.selector, "--color", "never"]
        elif suite.kind == "architecture":
            command = [sys.executable, "-m", "pytest", str(source), "-q", "--color=no",
                       "-p", "no:cacheprovider", f"--junitxml={junit}"]
        else:
            raise ValueError(f"unsupported suite kind: {suite.kind}")
        entry["command"] = command
        try:
            process = subprocess.run(command, cwd=root, capture_output=True, text=True,
                                     encoding="utf-8", errors="replace", timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {**entry, "status": "FAILED", "reason": str(exc)}
        output = process.stdout + process.stderr
        entry.update(returncode=process.returncode, output=output,
                     output_sha256=hashlib.sha256(output.encode()).hexdigest(),
                     source_sha256=before, source_hashes=source_hashes)
        if any(not (root / path).is_file() or digest(root / path) != expected
               for path, expected in source_hashes.items()):
            return {**entry, "status": "STALE", "reason": "test source changed during execution"}
        if suite.kind == "quantization":
            summaries = re.findall(r"test result: \w+\.\s+(\d+) passed;\s+(\d+) failed;\s+(\d+) ignored", output)
            passed = sum(int(row[0]) for row in summaries)
            failed = sum(int(row[1]) for row in summaries)
            skipped = sum(int(row[2]) for row in summaries)
        else:
            try:
                entry["junit"] = junit.read_text(encoding="utf-8")
                cases = list(ET.parse(junit).getroot().iter("testcase"))
            except (OSError, ET.ParseError) as exc:
                return {**entry, "status": "FAILED", "reason": f"unreadable JUnit report: {exc}"}
            failed = sum(case.find("failure") is not None or case.find("error") is not None for case in cases)
            skipped = sum(case.find("skipped") is not None for case in cases)
            passed = len(cases) - failed - skipped
        entry.update(passed=passed, failed=failed, skipped=skipped)
        entry["tested"] = process.returncode == 0 and passed > 0 and failed == 0 and skipped == 0
        entry["status"] = "TESTED" if entry["tested"] else "FAILED"
        entry["reason"] = (f"{passed} passing component tests" if entry["tested"] else
                           f"exit={process.returncode}, passed={passed}, failed={failed}, skipped={skipped}")
        return entry


def build_matrix(root: Path = ROOT, timeout: int = 90) -> dict:
    cache = {}
    entries = []
    for suite in suites():
        key = (suite.kind, suite.source, suite.selector)
        if key not in cache:
            cache[key] = run_suite(root, suite, timeout)
        entries.append({**cache[key], "name": suite.name})
    return {
        "schema": "atlas.phase2.component_test_matrix/1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": "Component tests only; not full-model inference, backend parity or cross-product compatibility.",
        "generator_sha256": digest(Path(__file__)),
        "tested_count": sum(entry["tested"] for entry in entries),
        "entries": entries,
    }


def validate_matrix(matrix: dict, root: Path = ROOT) -> list[str]:
    errors = []
    for entry in matrix["entries"]:
        if not entry["tested"]:
            continue
        if entry.get("status") != "TESTED" or entry.get("returncode") != 0 or \
                entry.get("passed", 0) <= 0 or entry.get("failed") != 0 or entry.get("skipped") != 0:
            errors.append(f"{entry['name']}: advertised without a passing, nonempty suite")
        output = entry.get("output", "")
        if not output or hashlib.sha256(output.encode()).hexdigest() != entry.get("output_sha256"):
            errors.append(f"{entry['name']}: output evidence is missing or changed")
        source = (root / entry["source"]).resolve()
        if not source.is_relative_to(root.resolve()) or not source.is_file() or digest(source) != entry.get("source_sha256"):
            errors.append(f"{entry['name']}: test source is missing or changed")
        if not isinstance(entry.get("command"), list) or not entry["command"]:
            errors.append(f"{entry['name']}: no executed command")
        hashes = entry.get("source_hashes", {})
        if not hashes:
            errors.append(f"{entry['name']}: no implementation/test source hashes")
        for path, expected in hashes.items():
            artifact = (root / path).resolve()
            if not artifact.is_relative_to(root.resolve()) or not artifact.is_file() or digest(artifact) != expected:
                errors.append(f"{entry['name']}: implementation/test source changed: {path}")
        if entry["kind"] == "quantization":
            summaries = re.findall(
                r"test result: \w+\.\s+(\d+) passed;\s+(\d+) failed;\s+(\d+) ignored", output)
            evidence = tuple(sum(int(row[i]) for row in summaries) for i in range(3))
        else:
            try:
                cases = list(ET.fromstring(entry.get("junit", "")).iter("testcase"))
                failed = sum(case.find("failure") is not None or case.find("error") is not None for case in cases)
                skipped = sum(case.find("skipped") is not None for case in cases)
                evidence = (len(cases) - failed - skipped, failed, skipped)
            except ET.ParseError:
                evidence = (0, 1, 0)
        if evidence != (entry.get("passed"), entry.get("failed"), entry.get("skipped")):
            errors.append(f"{entry['name']}: test summary disagrees with execution evidence")
    if matrix["tested_count"] != sum(entry["tested"] for entry in matrix["entries"]):
        errors.append("tested_count disagrees with entries")
    return errors


def write_matrix(matrix: dict, root: Path = ROOT) -> None:
    errors = validate_matrix(matrix, root)
    if errors:
        raise ValueError("; ".join(errors))
    json_path = root / "COMPATIBILITY.json"
    previous = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
    previous["phase2"] = matrix
    json_path.write_text(json.dumps(previous, indent=2), encoding="utf-8")
    markdown = root / "COMPATIBILITY.md"
    previous_text = markdown.read_text(encoding="utf-8") if markdown.exists() else "# ATLAS Compatibility\n"
    lines = ["## Phase 2 component test evidence", "", matrix["scope"], "",
             "| Kind | Component | Status | Evidence |", "| --- | --- | --- | --- |"]
    for entry in matrix["entries"]:
        reason = entry["reason"].replace("|", "\\|").replace("\n", " ")[:180]
        lines.append(f"| {entry['kind']} | {entry['name']} | {entry['status']} | {reason} |")
    markdown.write_text(previous_text.partition(MARKER)[0] + MARKER + "\n".join(lines) + "\n",
                        encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    matrix = build_matrix(timeout=args.timeout)
    write_matrix(matrix)
    for entry in matrix["entries"]:
        print(f"{entry['kind']} {entry['name']}: {entry['status']}: {entry['reason']}")
    print(f"Generated matrix: {matrix['tested_count']}/{len(matrix['entries'])} component suites tested.")
    return 0 if all(entry["tested"] for entry in matrix["entries"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
