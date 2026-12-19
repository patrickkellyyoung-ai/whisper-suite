"""WHISP-379: `whisper gen-tests <file.wh>` generate executable `.wh` unit tests."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List


def generate_wh_tests(source: str) -> str:
    fn_re = re.compile(r"^\s*(?:pub\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)")
    tests: List[str] = ["// Auto-generated Whisper unit tests", ""]
    for line in source.splitlines():
        m = fn_re.match(line)
        if not m:
            continue
        name, params_str = m.group(1), m.group(2).strip()
        if name == "main":
            continue
        argc = len([p for p in params_str.split(",") if p.strip()]) if params_str else 0
        sample_args = ", ".join(["1"] * argc)
        tests.append(f"fn test_{name}() {{")
        tests.append(f"    let res = {name}({sample_args})")
        tests.append("    assert_ne(res, null)")
        tests.append("}")
        tests.append("")
    return "\n".join(tests).rstrip() + "\n"


def generate_tests_for_file(file_path: str | Path) -> str:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return generate_wh_tests(path.read_text(encoding="utf-8"))
