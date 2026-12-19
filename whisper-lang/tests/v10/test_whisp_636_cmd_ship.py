"""WHISP-636 acceptance: `whisper ship <file.wh>` unified release packager."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.cli.cmd_ship import (  # noqa: E402
    ShipError, run_cmd_ship, ship,
)

SRC = 'fn main() {\n  let msg = "Hello Whisper"\n  print(msg)\n}\nmain()\n'


def _write_wh(tmp_path: Path, name: str = "hello.wh") -> Path:
    wh = tmp_path / name
    wh.write_text(SRC, encoding="utf-8")
    return wh


def test_ship_all_produces_three_targets(tmp_path: Path) -> None:
    wh = _write_wh(tmp_path)
    artifacts = ship(wh, target="all")
    kinds = {a.target for a in artifacts}
    assert kinds == {"js", "wasm", "exe"}
    for a in artifacts:
        assert Path(a.path).is_file() and a.bytes > 0


def test_ship_js_artifact(tmp_path: Path) -> None:
    wh = _write_wh(tmp_path)
    artifacts = ship(wh, target="js")
    assert len(artifacts) == 1 and artifacts[0].target == "js"
    js = Path(artifacts[0].path).read_text(encoding="utf-8")
    assert js.startswith("// Whisper")
    assert "console.log" in js


def test_ship_wasm_artifact_is_valid_binary(tmp_path: Path) -> None:
    wh = _write_wh(tmp_path)
    artifacts = ship(wh, target="wasm")
    assert len(artifacts) == 1 and artifacts[0].target == "wasm"
    data = Path(artifacts[0].path).read_bytes()
    assert data[:4] == b"\x00asm"
    assert data[4:8] == b"\x01\x00\x00\x00"


def test_ship_exe_artifact_bundle(tmp_path: Path) -> None:
    wh = _write_wh(tmp_path)
    artifacts = ship(wh, target="exe")
    assert len(artifacts) == 3  # .js, .pyw, .bat
    names = {Path(a.path).name for a in artifacts}
    assert "hello.js" in names
    assert "hello.pyw" in names
    assert "hello.bat" in names


def test_ship_default_out_dir_is_dist(tmp_path: Path) -> None:
    wh = _write_wh(tmp_path)
    artifacts = ship(wh, target="js")
    assert Path(artifacts[0].path).parent == tmp_path / "dist"


def test_ship_custom_out_dir(tmp_path: Path) -> None:
    wh = _write_wh(tmp_path)
    out = tmp_path / "release"
    artifacts = ship(wh, target="js", out_dir=out)
    assert Path(artifacts[0].path).parent == out


def test_ship_missing_source_raises(tmp_path: Path) -> None:
    with pytest.raises(ShipError, match="not found"):
        ship(tmp_path / "nope.wh")


def test_ship_invalid_target_raises(tmp_path: Path) -> None:
    wh = _write_wh(tmp_path)
    with pytest.raises(ShipError, match="unsupported ship target"):
        ship(wh, target="rust")


def test_run_cmd_ship_cli(tmp_path: Path) -> None:
    wh = _write_wh(tmp_path)
    class Args:
        file = str(wh)
        target = "all"
        out = None
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = run_cmd_ship(Args())
    assert rc == 0
    assert "packaged" in buf.getvalue()
    assert (tmp_path / "dist" / "hello.js").is_file()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    for t in tests:
        try:
            t(tmp)
        except TypeError:
            t()
        print(f"  ok {t.__name__}")
    print("WHISP-636 PASS: whisper ship unified release packager verified")
    print("WHISP636_CMD_SHIP_OK")
