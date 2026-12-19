"""WHISP-210: trait dispatch and missing-method conformance."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.traits_rt import TraitError, TraitRuntime  # noqa: E402

TOKEN = "WHISP_210_OK"

TRAIT = """
trait Printable:
    fn fmt(self) -> string
    fn label(self) -> string
"""


def test_dispatch_uses_impl_and_default() -> None:
    rt = TraitRuntime()
    names = rt.load_trait(TRAIT)
    assert names == ["fmt", "label"]
    rt.set_default("Printable", "label", lambda _self: "item")
    rt.load_impl(
        "impl Printable for Item:\n    fn fmt(self) -> string\n",
        {"fmt": lambda self: f"Item({self})"},
    )
    assert rt.call("Printable", "Item", "fmt", 7) == "Item(7)"
    assert rt.call("Printable", "Item", "label", 7) == "item"


def test_missing_required_method_is_rejected() -> None:
    rt = TraitRuntime()
    rt.load_trait(TRAIT)
    rt.set_default("Printable", "label", lambda _self: "item")
    try:
        rt.load_impl(
            "impl Printable for Bare:\n    fn label(self) -> string\n",
            {"label": lambda _self: "bare"},
        )
    except TraitError as exc:
        assert "fmt" in exc.message
        assert "Bare" in exc.message
        return
    raise AssertionError("missing fmt was accepted")


def main() -> int:
    import pytest
    rc = pytest.main([__file__, "-q"])
    if rc != 0:
        print("FAIL traits")
        return int(rc) or 1
    print("PASS traits=2")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
