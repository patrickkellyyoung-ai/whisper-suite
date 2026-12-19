"""Acceptance test for WHISP-232: `@derive(Json, Eq, Debug)` macro/template expansion."""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from whisper_lang.frontend.derive import (  # noqa: E402
    derive_runtime_roundtrip,
    expand_derives,
    parse_derive_structs,
)


def test_derive_json_eq_debug_roundtrip() -> None:
    src = """
@derive(Json, Eq, Debug, Clone)
type User {
    id: int,
    name: str,
}
"""
    structs = parse_derive_structs(src)
    assert len(structs) == 1
    sdef = structs[0]
    assert sdef.name == "User"
    assert sdef.derives == ["Json", "Eq", "Debug", "Clone"]
    assert [f.name for f in sdef.fields] == ["id", "name"]

    expanded = expand_derives(src)
    for fn_name in ("User_eq", "User_clone", "User_debug", "User_to_json", "User_from_json"):
        assert fn_name in expanded

    rt = derive_runtime_roundtrip(sdef, {"id": 7, "name": "Gina"})
    assert rt["eq_self"] is True
    assert rt["cloned"] == {"id": 7, "name": "Gina"}
    assert rt["debug"] == "User(id=7, name='Gina')"
    assert rt["roundtrip"] == {"id": 7, "name": "Gina"}


if __name__ == "__main__":
    test_derive_json_eq_debug_roundtrip()
    print("WHISP-232 PASS: @derive(Json, Eq, Debug, Clone) round-trip verified.")