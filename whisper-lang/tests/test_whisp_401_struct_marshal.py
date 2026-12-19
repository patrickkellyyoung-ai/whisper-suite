"""WHISP-401 acceptance: Struct <-> dataclass/dict marshaling, zero-copy leaves."""
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.py_struct_marshal import (  # noqa: E402
    StructMarshalError, schema_for, schema_for_dict, struct_field, to_dataclass,
    to_dict, to_struct,
)
from whisper_lang.vm.values import List as WList, Struct  # noqa: E402


@dataclass
class Address:
    city: str
    zip_code: int


@dataclass
class Person:
    name: str
    age: int
    score: float = 0.0
    address: Address | None = None
    tags: list = field(default_factory=list)


def test_dataclass_to_struct_and_back():
    person = Person("Ada", 36, 9.5, Address("Oslo", 150), ["math", "code"])
    struct = to_struct(person)
    assert isinstance(struct, Struct) and struct.name == "Person"
    assert [k for k, _ in struct.fields] == ["name", "age", "score", "address", "tags"]
    assert struct_field(struct, "name") == "Ada"
    nested = struct_field(struct, "address")
    assert isinstance(nested, Struct) and struct_field(nested, "city") == "Oslo"
    assert to_dataclass(struct, Person) == person


def test_zero_copy_leaves_shared_by_reference():
    blob = b"\x01\x02\x03"
    name = "shared-name-" + "x" * 40  # beyond interning: identity must be real sharing
    person = Person(name, 1, 0.5, None, [blob])
    struct = to_struct(person)
    assert struct_field(struct, "name") is name
    assert struct_field(struct, "score") is person.score or \
        struct_field(struct, "score") == 0.5
    tags = struct_field(struct, "tags")
    assert tags[0] is blob  # list element shared, not copied
    # deep mode boxes into VM values instead of sharing raw leaves.
    deep_struct = to_struct(person, deep=True)
    assert not isinstance(struct_field(deep_struct, "name"), str)
    assert to_dict(deep_struct)["name"] == name


def test_dict_marshaling_with_schema():
    schema = schema_for(Person)
    struct = to_struct({"name": "Bo", "age": 2, "address": {"city": "Bergen",
                                                           "zip_code": 5003}},
                       schema)
    assert struct_field(struct, "score") == 0.0  # dataclass default filled
    plain = to_dict(struct, schema)
    assert plain["address"] == {"city": "Bergen", "zip_code": 5003}
    assert to_dataclass(struct, Person).address == Address("Bergen", 5003)

    inferred = schema_for_dict("Point", {"x": 1, "y": 2})
    st = to_struct({"x": 3, "y": 4}, inferred)
    assert st.name == "Point" and to_dict(st) == {"x": 3, "y": 4}


def test_type_validation_is_strict():
    with pytest.raises(StructMarshalError, match="expected int"):
        to_struct(Person("A", "not-an-int"))  # type: ignore[arg-type]
    with pytest.raises(StructMarshalError, match="expected int"):
        to_struct(Person("A", True))  # bool must not pass as int
    with pytest.raises(StructMarshalError, match="expected str"):
        to_struct({"name": 5, "age": 1}, schema_for(Person))
    with pytest.raises(StructMarshalError, match="unknown field"):
        to_struct({"name": "A", "age": 1, "bogus": 2}, schema_for(Person))
    with pytest.raises(StructMarshalError, match="missing required field"):
        to_struct({"age": 1}, schema_for(Person))
    with pytest.raises(StructMarshalError):
        to_struct(42)
    with pytest.raises(StructMarshalError):
        to_dataclass(to_struct(Person("A", 1)), dict)  # type: ignore[arg-type]


def test_unmarshal_missing_and_extra_fields():
    struct = Struct("Person", (("name", "X"), ("age", 5), ("surprise", 1)))
    with pytest.raises(StructMarshalError, match="unexpected field"):
        to_dataclass(struct, Person)
    assert to_dataclass(struct, Person, strict=False).name == "X"
    missing = Struct("Person", (("name", "X"),))  # age has no default
    with pytest.raises(StructMarshalError, match="missing field"):
        to_dataclass(missing, Person)


def test_cycle_rejected():
    data: dict = {"name": "Loop"}
    data["self"] = data
    schema = schema_for_dict("Loop", {"name": "x", "self": {}})
    with pytest.raises(StructMarshalError, match="cycle"):
        to_struct(data, schema)


def test_vm_values_unbox_in_deep_mode():
    person = Person("Cy", 9, 2.5, Address("Tromsø", 9008), ["a"])
    struct = to_struct(person, deep=True)
    assert isinstance(struct_field(struct, "tags"), WList)
    assert to_dict(struct) == {"name": "Cy", "age": 9, "score": 2.5,
                                "address": {"city": "Tromsø", "zip_code": 9008},
                                "tags": ["a"]}


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: dataclass/dict round-trips; leaves shared by reference; strict typed errors")
        print("WHISP-401 PASS: zero-copy Whisper Struct <-> Python dataclass/dict marshaler v2")
    raise SystemExit(rc)
