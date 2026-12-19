"""WHISP-607: watch reruns only when the .wh file changes."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.cli.cmd_watch import WatchError, watch  # noqa: E402

TOKEN = "WHISP_607_OK"


def test_reload_on_change_and_idle_when_same(tmp_path: Path) -> None:
    source = tmp_path / "app.wh"
    source.write_text("let x = 1\n", encoding="utf-8")
    seen: list[str] = []

    def runner(text: str) -> int:
        seen.append(text)
        return 0

    first = watch(source, runner, cycles=2)
    assert first == [("reload", 0), ("idle", 0)]
    assert seen == ["let x = 1\n"]
    source.write_text("let x = 2\n", encoding="utf-8")
    second = watch(source, runner, cycles=1)
    assert second == [("reload", 0)]
    assert seen[-1] == "let x = 2\n"


def test_rejects_non_wh_file(tmp_path: Path) -> None:
    other = tmp_path / "notes.txt"
    other.write_text("nope", encoding="utf-8")
    try:
        watch(other, lambda _text: 0, cycles=1)
    except WatchError as exc:
        assert ".wh" in str(exc)
        return
    raise AssertionError("non-wh file was accepted")


def main() -> int:
    import pytest
    rc = pytest.main([__file__, "-q"])
    if rc != 0:
        print("FAIL watch")
        return int(rc) or 1
    print("PASS watch=2")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
