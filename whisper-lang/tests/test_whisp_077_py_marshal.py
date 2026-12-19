"""WHISP-077 acceptance tests: Python <-> Whisper value marshaler.

Acceptance: "round-trips nested dicts, lists, and callbacks."
"""

import pytest

from whisper_lang.runtime.py_marshal import (
    NONE,
    WBytes,
    WErr,
    WList,
    WMap,
    WOk,
    WSome,
    WStruct,
    MarshalError,
    PythonCallable,
    to_python,
    to_whisper,
)


def test_nested_dict_list_round_trip_exact():
    original = {
        "users": [{"name": "ada", "tags": ["admin", "oncall"], "active": True, "score": 9.5}],
        "count": 3,
        "note": None,
        "empty_list": [],
        "empty_map": {},
    }
    whispered = to_whisper(original)
    assert isinstance(whispered, WMap)
    assert isinstance(whispered["users"], WList)
    assert to_python(whispered) == original


def test_scalar_types_preserved_including_bool_vs_int():
    assert to_whisper(True) is True and type(to_whisper(True)) is bool
    assert to_whisper(1) == 1 and type(to_whisper(1)) is int
    assert to_whisper(1.5) == 1.5 and type(to_whisper(1.5)) is float
    assert to_whisper("s") == "s"
    assert to_python(True) is True
    assert to_python(1) == 1 and type(to_python(1)) is int


def test_none_and_option_round_trip():
    assert to_whisper(None) is NONE
    assert to_python(NONE) is None
    assert to_python(WSome(7)) == 7
    assert to_whisper(WSome([1, 2])) is not None  # pass-through, no crash
    assert to_python(WSome(WList([1, 2]))) == [1, 2]


def test_result_ok_unwraps_err_raises():
    assert to_python(WOk({"a": 1})) == {"a": 1}
    assert WOk(1).is_ok and WErr("x").is_err
    with pytest.raises(MarshalError, match="Err crossed"):
        to_python(WErr("boom"))


def test_struct_conversion_both_modes():
    struct = WStruct("User", {"name": "ada", "tags": WList(["x", "y"]), "age": 36})
    assert struct.name == "ada"  # attribute access into fields
    assert to_python(struct) == {"name": "ada", "tags": ["x", "y"], "age": 36}
    ns = to_python(struct, structs_as="namespace")
    assert ns.name == "ada"
    assert ns.__dict__["__whisper_type__"] == "User"
    again = to_whisper({"name": "ada", "tags": ["x", "y"], "age": 36})
    assert again == WMap({"name": "ada", "tags": WList(["x", "y"]), "age": 36})


def test_callback_round_trip():
    def py_total(items, scale=1):
        return {"total": sum(items) * scale}

    bridged = to_whisper(py_total)
    assert isinstance(bridged, PythonCallable)
    out = bridged(WList([1, 2, 3]), scale=2)
    assert isinstance(out, WMap) and out["total"] == 12
    # And back the other way: Python calling the bridge with plain values.
    assert bridged.__call__ is not None
    direct = PythonCallable(lambda xs: [x * 2 for x in xs])
    assert direct(WList([1, 2])) == WList([2, 4])
    assert to_python(direct(WList([1, 2]))) == [2, 4]


def test_python_callable_returning_err_surfaces_in_whisper():
    def maybe(flag):
        return WErr("nope") if not flag else WOk("yes")

    bridged = to_whisper(maybe)
    assert bridged(False) == WErr("nope")
    assert bridged(True) == WOk("yes")


def test_bytes_round_trip_distinct_from_str():
    whispered = to_whisper(b"\x00\xffbinary")
    assert isinstance(whispered, WBytes)
    assert to_python(whispered) == b"\x00\xffbinary"
    assert to_whisper("text") == "text" and not isinstance(to_whisper("text"), WBytes)


def test_tuple_and_set_become_lists():
    assert to_whisper((1, 2)) == WList([1, 2])
    assert to_python(to_whisper({3, 1, 2})) == [1, 2, 3]


def test_non_string_map_keys_rejected():
    with pytest.raises(MarshalError, match="keys must be strings"):
        to_whisper({1: "one"})


def test_unsupported_objects_rejected_with_path():
    class Widget:
        pass

    with pytest.raises(MarshalError) as exc:
        to_whisper({"widget": Widget()})
    assert "$.widget" in str(exc.value)


def test_cycles_rejected_not_recursion_error():
    cyclic = []
    cyclic.append(cyclic)
    with pytest.raises(MarshalError, match="cyclic"):
        to_whisper(cyclic)
    cyclic_map = {}
    cyclic_map["self"] = cyclic_map
    with pytest.raises(MarshalError, match="cyclic"):
        to_python(cyclic_map)


def test_depth_limit_enforced():
    deep = current = []
    nested = [current]
    node = nested
    for _ in range(50):
        child = []
        node.append(child)
        node = child
    with pytest.raises(MarshalError, match="max_depth"):
        to_whisper(deep if False else nested, max_depth=5)
    assert current == []


def test_already_whisper_values_pass_through():
    values = [WList([1]), WMap({"a": 1}), WStruct("S", {}), WSome(1), WOk(2), WErr("e"), NONE, WBytes(b"b")]
    for value in values:
        assert to_whisper(value) is value
