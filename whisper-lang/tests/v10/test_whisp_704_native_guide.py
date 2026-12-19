"""Compile and execute every documented native .wh example without source access."""
from pathlib import Path
import os
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from whisper_lang.codegen.native_compiler import build_native_exe

DOCUMENT = ROOT / "docs" / "NATIVE_GUIDE.md"
EXPECTED = (b"42\n", b"42\n", b"10\n")


@pytest.mark.parametrize("index", range(3))
def test_each_native_guide_example_builds_real_executable(index, tmp_path):
    programs = re.findall(r"```wh\s*\n(.*?)```", DOCUMENT.read_text(encoding="utf-8"), re.DOTALL)
    assert len(programs) == len(EXPECTED), "Keep native documentation execution coverage synchronized"
    source = tmp_path / f"native_{index}.wh"
    source.write_text(programs[index])
    executable = tmp_path / f"native_{index}.exe"
    build_native_exe(source, executable, release=True)
    source.unlink()
    outside = tmp_path / "outside"
    outside.mkdir()
    env = dict(os.environ)
    if os.name == "nt":
        env["PATH"] = str(Path(os.environ["SystemRoot"]) / "System32")
    result = subprocess.run([str(executable)], cwd=outside, env=env, capture_output=True,
                            check=True, timeout=5)
    assert result.stdout == EXPECTED[index] and executable.stat().st_size > 0


def test_unknown_native_function_is_real_compile_failure(tmp_path):
    source = tmp_path / "invalid.wh"
    source.write_text("fn main():\n    unsupported_native_operation()\n")
    with pytest.raises(RuntimeError, match="rustc failed.*cannot find function"):
        build_native_exe(source, tmp_path / "invalid.exe")
    assert not (tmp_path / "invalid.exe").exists()


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-704 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
