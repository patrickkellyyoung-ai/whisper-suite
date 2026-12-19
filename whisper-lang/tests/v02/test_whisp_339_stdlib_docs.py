"""Execute every Whisper example in the v2 standard-library reference."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.registry_v2 import StdlibRegistryV2
from whisper_lang.vm.full_runtime import run_whisper_program

DOC = ROOT / "docs" / "STDLIB_V2.md"
FENCE = re.compile(r"```whisper\s*\n(.*?)\n```", re.DOTALL)


def test_all_registered_modules_have_executable_documented_examples() -> None:
    examples = FENCE.findall(DOC.read_text(encoding="utf-8"))
    registry = StdlibRegistryV2()
    modules = registry.list_modules()
    documented = {
        match.group(1)
        for code in examples
        if (match := re.search(r"^import\s+std\.([\w]+)\s+as\s+\w+", code, re.MULTILINE))
    }
    assert len(modules) >= 40, f"expected 40+ stdlib modules, got {len(modules)}"
    assert documented == set(modules), (
        f"missing examples: {sorted(set(modules) - documented)}; "
        f"unknown examples: {sorted(documented - set(modules))}"
    )
    assert len(examples) == len(modules), "keep one independently runnable example per module"

    for index, code in enumerate(examples, start=1):
        try:
            run_whisper_program(code, call_main=False, capture_stdout=False)
        except Exception as exc:
            raise AssertionError(f"stdlib example {index} failed:\n{code}\n{exc}") from exc


def main() -> None:
    test_all_registered_modules_have_executable_documented_examples()
    print("WHISP-339 PASS")


if __name__ == "__main__":
    main()
