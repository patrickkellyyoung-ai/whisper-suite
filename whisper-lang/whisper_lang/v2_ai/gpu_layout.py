"""Verify WGSL uniform structs and matching host buffer layouts."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Union


class LayoutError(ValueError):
    """A shader declaration or host layout is incompatible with its buffer."""


@dataclass(frozen=True)
class Vector:
    width: int
    scalar: str = "f32"


@dataclass(frozen=True)
class Matrix:
    columns: int
    rows: int
    scalar: str = "f32"


@dataclass(frozen=True)
class Array:
    element: UniformType
    count: int


@dataclass(frozen=True)
class Field:
    name: str
    type: UniformType
    align: int | None = None
    size: int | None = None


@dataclass(frozen=True)
class Struct:
    fields: tuple[Field, ...]


UniformType = Union[str, Vector, Matrix, Array, Struct]


@dataclass(frozen=True)
class MemberLayout:
    name: str
    offset: int
    size: int
    layout: Layout


@dataclass(frozen=True)
class Layout:
    size: int
    align: int
    stride: int | None = None
    members: tuple[MemberLayout, ...] = ()
    element: Layout | None = None


def _round_up(alignment: int, value: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def uniform_layout(
    struct: Struct, *, standard_layout: bool = False, shader_f16: bool = False
) -> Layout:
    """Compute shader offsets, rejecting invalid legacy uniform layouts instead of padding them.

    Set standard_layout only when uniform_buffer_standard_layout is enabled.
    """
    def compute(ty: UniformType, path: str) -> Layout:
        if isinstance(ty, str):
            if ty in ("f32", "i32", "u32"):
                return Layout(4, 4)
            if ty == "f16" and shader_f16:
                return Layout(2, 2)
            raise LayoutError(f"{path}: unsupported uniform scalar {ty!r}")
        if isinstance(ty, Vector):
            if ty.width not in (2, 3, 4):
                raise LayoutError(f"{path}: vector width must be 2, 3, or 4")
            unit = compute(ty.scalar, path).size
            return Layout(ty.width * unit, (2 if ty.width == 2 else 4) * unit)
        if isinstance(ty, Matrix):
            if ty.columns not in (2, 3, 4) or ty.scalar not in ("f32", "f16"):
                raise LayoutError(f"{path}: matrix requires 2 to 4 columns of floating-point vectors")
            column = compute(Vector(ty.rows, ty.scalar), path)
            stride = _round_up(column.align, column.size)
            return Layout(ty.columns * stride, column.align, stride, element=column)
        if isinstance(ty, Array):
            if type(ty.count) is not int or ty.count <= 0:
                raise LayoutError(f"{path}: uniform arrays require a positive fixed element count")
            element = compute(ty.element, f"{path}[]")
            stride = _round_up(element.align, element.size)
            if not standard_layout and stride % 16:
                raise LayoutError(f"{path}: array stride {stride} is not a multiple of 16")
            return Layout(ty.count * stride, element.align, stride, element=element)
        if not isinstance(ty, Struct) or not ty.fields:
            raise LayoutError(f"{path}: expected a nonempty uniform structure")
        offset, align = 0, 1
        members = []
        names: set[str] = set()
        nested_end = 0
        for field in ty.fields:
            member_path = f"{path}.{field.name}"
            if not field.name or field.name in names:
                raise LayoutError(f"{member_path}: empty or duplicate field")
            names.add(field.name)
            layout = compute(field.type, member_path)
            alignment = layout.align if field.align is None else field.align
            size = layout.size if field.size is None else field.size
            if type(alignment) is not int or alignment < layout.align or alignment & (alignment - 1):
                raise LayoutError(f"{member_path}: invalid @align({alignment}) for alignment {layout.align}")
            if type(size) is not int or size < layout.size:
                raise LayoutError(f"{member_path}: invalid @size({size}) for size {layout.size}")
            offset = _round_up(alignment, offset)
            if not standard_layout and isinstance(field.type, (Array, Struct)) and offset % 16:
                raise LayoutError(f"{member_path}: offset {offset} must be a multiple of 16")
            if offset < nested_end:
                raise LayoutError(f"{member_path}: offset {offset} overlaps nested-struct spacing through {nested_end}")
            if not standard_layout and isinstance(field.type, Struct):
                nested_end = offset + _round_up(16, layout.size)
            members.append(MemberLayout(field.name, offset, size, layout))
            offset += size
            align = max(align, alignment)
        return Layout(_round_up(align, offset), align, members=tuple(members))

    if not isinstance(struct, Struct):
        raise LayoutError("uniform buffer layout requires a root structure")
    return compute(struct, "uniform")


def verify_host_layout(
    layout: Layout, *, byte_size: int, offsets: Mapping[str, int], strides: Mapping[str, int]
) -> None:
    """Match one host record to shader bytes, with dotted fields and [] element paths."""
    expected_offsets: dict[str, int] = {}
    expected_strides: dict[str, int] = {}

    def walk(node: Layout, path: str, offset: int) -> None:
        if node.stride is not None:
            expected_strides[path] = node.stride
        if node.element is not None:
            walk(node.element, f"{path}[]", offset)
        for member in node.members:
            name = f"{path}.{member.name}" if path else member.name
            expected_offsets[name] = offset + member.offset
            walk(member.layout, name, offset + member.offset)

    walk(layout, "", 0)
    if byte_size != layout.size:
        raise LayoutError(f"host byte size: expected {layout.size}, got {byte_size}")
    for label, expected, actual in (
        ("offset", expected_offsets, offsets), ("stride", expected_strides, strides)
    ):
        for name in sorted(expected.keys() | actual.keys()):
            if name not in actual or name not in expected or actual[name] != expected[name]:
                raise LayoutError(f"host {label} {name}: expected {expected.get(name)}, got {actual.get(name)}")


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_033_gpu_layout.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-033-R2 GPU LAYOUT PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
