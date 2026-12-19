"""WHISP-255: Tests for incremental native build cache (`whisper build --native`)."""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_cache import NativeBuildCache


def test_incremental_cache_hit_under_50ms() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src = tmp / "app.wh"
        src.write_text("let x = 42\n", encoding="utf-8")
        out_exe = tmp / "dist" / "app.exe"
        cache = NativeBuildCache(tmp / ".wh_cache")

        compile_calls = 0

        def fake_compile(sources: list[Path], target: Path) -> Path:
            nonlocal compile_calls
            compile_calls += 1
            time.sleep(0.06)  # simulate rustc work
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"MZ_FAKE_EXE")
            return target

        _, hit1 = cache.build_or_get([src], out_exe, fake_compile, flags=["-O"])
        assert hit1 is False and compile_calls == 1

        t0 = time.perf_counter()
        _, hit2 = cache.build_or_get([src], out_exe, fake_compile, flags=["-O"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert hit2 is True and compile_calls == 1
        assert elapsed_ms < 50.0, f"cache hit took {elapsed_ms:.2f}ms (>= 50ms)"

        # Changing flags invalidates cache
        _, hit3 = cache.build_or_get([src], out_exe, fake_compile, flags=["-g"])
        assert hit3 is False and compile_calls == 2


def main() -> int:
    test_incremental_cache_hit_under_50ms()
    print("WHISP-255 PASS: incremental native build cache hit <50ms verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
