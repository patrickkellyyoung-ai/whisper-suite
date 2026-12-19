"""Check the ATLAS v3 migration guide against the checked-out native CLI."""
from __future__ import annotations

import argparse
import re
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GUIDE = ROOT / "docs" / "ATLAS_V3_MIGRATION.md"
CLI = "atlas.native.cutover.atlas_v3_cli"
MODES = {"doctor", "inspect", "bench", "serve"}


def validate_guide(text: str, parser: argparse.ArgumentParser) -> dict[str, argparse.Namespace]:
    commands = {}
    for block in re.findall(r"^```powershell\n(.*?)^```", text, re.MULTILINE | re.DOTALL):
        for line in block.splitlines():
            if not line.startswith(f"python -m {CLI} "):
                continue
            try:
                options = parser.parse_args(shlex.split(line)[3:])
            except SystemExit as exc:
                raise ValueError(f"Native CLI rejected documented command: {line}") from exc
            mode = next((name for name in sorted(MODES) if getattr(options, name)), None)
            if mode is None or mode in commands:
                raise ValueError(f"Missing or duplicate native CLI mode: {line}")
            commands[mode] = options
    missing = MODES - commands.keys()
    if missing:
        raise ValueError(f"Guide omits native CLI modes: {', '.join(sorted(missing))}")
    serve = commands["serve"]
    if serve.host != "127.0.0.1" or not 1 <= serve.port <= 65535 or serve.db is None:
        raise ValueError("Staging example must use loopback, a valid port, and a separate registry")
    for route in ("/health", "/ready", "/v1/models"):
        if f"http://{serve.host}:{serve.port}{route}" not in text:
            raise ValueError(f"Guide omits a staging verification URL for {route}")
    return commands


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate examples without running the CPU benchmark")
    args = parser.parse_args(argv)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from atlas.native.cutover.atlas_v3_cli import build_parser, run_benchmark

    try:
        text = GUIDE.read_text(encoding="utf-8")
        commands = validate_guide(text, build_parser())
        print(f"Validated {len(commands)} documented CLI modes and 3 staging URLs.")
        if args.check:
            return 0
        bad_examples = (text.replace("--host 127.0.0.1", "--host 0.0.0.0"), text.replace("/v1/models", "/models"))
        for malformed in bad_examples:
            try:
                validate_guide(malformed, build_parser())
            except ValueError:
                continue
            raise RuntimeError("Guide validator accepted a broken staging example")

        bench = commands["bench"]
        report = run_benchmark(backend=bench.backend, size=bench.size, repeats=bench.repeats)
        if not report["verified"] or not 0 <= report["max_abs_error"] <= 1e-6:
            raise RuntimeError(f"Documented benchmark did not meet the numerical gate: {report}")
        print(f"{report['backend']} verified {report['size']} elements; max error {report['max_abs_error']:.3g}")
        print("ATLAS3_194_R2_OK")
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Migration guide check failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
