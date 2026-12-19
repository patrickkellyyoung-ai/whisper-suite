"""WHISP-040: reject use-after-move on owned resources."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.ownership import OwnershipError, check  # noqa: E402

TOKEN = "WHISP_040_OK"


def test_rejects_use_after_move_of_owned_file() -> None:
    source = """
    let f: File = open()
    move f
    use f
    """
    try:
        check(source)
    except OwnershipError as exc:
        assert exc.name == "f"
        assert "use after move" in str(exc)
        return
    raise AssertionError("use after move was accepted")


def test_copy_type_stays_usable_and_use_before_move_is_ok() -> None:
    check("""
    let n: int = 1
    move n
    use n
    let f: File = open()
    use f
    move f
    """)


def test_inner_scope_does_not_hide_outer_move() -> None:
    source = """
    let f: File = open()
    {
        let g: File = open()
        move g
    }
    move f
    use f
    """
    try:
        check(source)
    except OwnershipError as exc:
        assert exc.name == "f"
        return
    raise AssertionError("outer use after move was accepted")


def main() -> int:
    import pytest
    rc = pytest.main([__file__, "-q"])
    if rc != 0:
        print("FAIL ownership")
        return int(rc) or 1
    print("PASS ownership=3")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
