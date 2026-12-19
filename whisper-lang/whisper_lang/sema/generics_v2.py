"""Generic functions & parameterized structs (Box<T>) with trait bounds for Whisper v0.2."""
from __future__ import annotations


class TraitBoundError(TypeError):
    """Raised when a concrete type argument does not satisfy a trait bound."""


class GenericStructDef:
    def __init__(
        self,
        name: str,
        type_params: tuple[str, ...],
        bounds: dict[str, tuple[str, ...]],
        fields: dict[str, str],
    ) -> None:
        self.name = name
        self.type_params = type_params
        self.bounds = bounds
        self.fields = fields


class InstantiatedStruct:
    def __init__(self, name: str, type_args: tuple[str, ...], fields: dict[str, str]) -> None:
        self.name = name
        self.type_args = type_args
        self.fields = fields


class GenericRegistry:
    """Type-check and instantiate generic structs and functions with trait bounds."""

    def __init__(self) -> None:
        self._traits: dict[str, set[str]] = {
            "Comparable": {"Int", "Float", "Str"},
            "Equatable": {"Int", "Float", "Str", "Bool"},
        }
        self._structs: dict[str, GenericStructDef] = {}

    def register_trait_impl(self, trait_name: str, type_name: str) -> None:
        self._traits.setdefault(trait_name, set()).add(type_name)

    def register_struct(self, defn: GenericStructDef) -> None:
        self._structs[defn.name] = defn

    def instantiate_struct(self, name: str, type_args: tuple[str, ...]) -> InstantiatedStruct:
        defn = self._structs[name]
        if len(type_args) != len(defn.type_params):
            raise TypeError(f"{name} expects {len(defn.type_params)} type args, got {len(type_args)}")
        subst = dict(zip(defn.type_params, type_args))
        for param, concrete in subst.items():
            for req_trait in defn.bounds.get(param, ()):
                if concrete not in self._traits.get(req_trait, set()):
                    raise TraitBoundError(f"Type {concrete} does not implement {req_trait}")
        resolved_fields = {fname: subst.get(ftype, ftype) for fname, ftype in defn.fields.items()}
        return InstantiatedStruct(name=f"{name}<{','.join(type_args)}>", type_args=type_args, fields=resolved_fields)


def main() -> int:
    reg = GenericRegistry()
    reg.register_struct(
        GenericStructDef(
            name="Box",
            type_params=("T",),
            bounds={"T": ("Comparable",)},
            fields={"value": "T"},
        )
    )
    for ty in ("Int", "Float", "Str"):
        inst = reg.instantiate_struct("Box", (ty,))
        assert inst.fields["value"] == ty

    try:
        reg.instantiate_struct("Box", ("Bool",))
        raise AssertionError("Expected TraitBoundError for Bool: Comparable")
    except TraitBoundError:
        pass

    print("WHISP_211_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
