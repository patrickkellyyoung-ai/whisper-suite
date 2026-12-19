"""WHISP-264: Tests for native `.exe` `build.wh` custom pre-build hook support."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.build_hooks import run_build_hook


def test_build_hook_generates_version_const() -> None:
    with tempfile.TemporaryDirectory() as td:
        proj = Path(td)
        (proj / "build.wh").write_text(
            'let ver = "0.2.0"\n'
            'print("wh:emit_const version.rs APP_VERSION=" + ver)\n',
            encoding="utf-8",
        )
        res = run_build_hook(proj)
        assert res.ran is True
        assert len(res.generated_files) == 1
        gen_file = res.generated_files[0]
        assert gen_file.name == "version.rs"
        assert 'pub const APP_VERSION: &str = "0.2.0";' in gen_file.read_text(encoding="utf-8")


def test_missing_build_hook_is_noop() -> None:
    with tempfile.TemporaryDirectory() as td:
        res = run_build_hook(Path(td))
        assert res.ran is False
        assert res.generated_files == []


def main() -> int:
    test_build_hook_generates_version_const()
    test_missing_build_hook_is_noop()
    print("WHISP-264 PASS: build.wh custom pre-build hook generation verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
