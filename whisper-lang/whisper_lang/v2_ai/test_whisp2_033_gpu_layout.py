import pytest

from gpu_layout import Array, Field, LayoutError, Matrix, Struct, Vector, uniform_layout, verify_host_layout


def test_vec3_tail_matrix_column_stride_and_host_offsets():
    layout = uniform_layout(Struct((
        Field("normal", Vector(3)), Field("weight", "f32"), Field("transform", Matrix(3, 2)),
    )))
    assert (layout.align, layout.size) == (16, 48)
    offsets = {"normal": 0, "weight": 12, "transform": 16}
    verify_host_layout(layout, byte_size=48, offsets=offsets, strides={"transform": 8})
    with pytest.raises(LayoutError, match=r"host stride transform: expected 8, got 16"):
        verify_host_layout(layout, byte_size=48, offsets=offsets, strides={"transform": 16})


def test_legacy_arrays_require_explicit_natural_stride_and_aligned_member():
    with pytest.raises(LayoutError, match="array stride 4 is not a multiple of 16"):
        uniform_layout(Struct((Field("samples", Array("f32", 3)),)))
    padded_sample = Struct((Field("value", "f32", size=16),))
    with pytest.raises(LayoutError, match="offset 4 must be a multiple of 16"):
        uniform_layout(Struct((Field("index", "u32"), Field("samples", Array(padded_sample, 2)))))
    layout = uniform_layout(Struct((
        Field("index", "u32"), Field("samples", Array(padded_sample, 2), align=16),
    )))
    verify_host_layout(layout, byte_size=48, offsets={
        "index": 0, "samples": 16, "samples[].value": 16,
    }, strides={"samples": 16})


def test_nested_struct_spacing_is_distinct_from_standard_layout():
    child = Struct((Field("scalar", "f32"),))
    plan = Struct((Field("child", child), Field("next", "u32"), Field("samples", Array("f32", 2))))
    with pytest.raises(LayoutError, match="overlaps nested-struct spacing through 16"):
        uniform_layout(plan)
    layout = uniform_layout(plan, standard_layout=True)
    verify_host_layout(layout, byte_size=16, offsets={
        "child": 0, "child.scalar": 0, "next": 4, "samples": 8,
    }, strides={"samples": 4})


def test_f16_requires_shader_feature_and_invalid_attributes_are_rejected():
    plan = Struct((Field("color", Vector(3, "f16")), Field("alpha", "f16")))
    with pytest.raises(LayoutError, match="unsupported uniform scalar 'f16'"):
        uniform_layout(plan)
    verify_host_layout(uniform_layout(plan, shader_f16=True), byte_size=8,
                       offsets={"color": 0, "alpha": 6}, strides={})
    with pytest.raises(LayoutError, match=r"invalid @align\(6\)"):
        uniform_layout(Struct((Field("scalar", "f32", align=6),)))
