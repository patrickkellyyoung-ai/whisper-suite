"""Verify tensor types through the real Whisper lexer and canonical parser."""
import pytest

from whisper_lang.frontend.unified_parser import ParseError, parse_module


def test_tensor_shapes_inside_function_signature_and_nested_type():
    module = parse_module(
        "fn predict(x: tensor<f32,[N, 128, ?]>, bias: list[tensor<f64, []>]?) "
        "-> tensor<f32, [N, 0,]> { return x }\n"
    )
    fn = module.items[0]
    assert fn.params[0].type == "tensor<f32, [N, 128, ?]>"
    assert fn.params[1].type == "list[tensor<f64, []>]?"
    assert fn.return_type == "tensor<f32, [N, 0]>"


@pytest.mark.parametrize("shape", ["[-1]", "[2.5]", "[N 4]"])
def test_bad_shape_has_a_source_span(shape):
    source = f"fn predict(x: tensor<f32,{shape}>) {{ return x }}\n"
    with pytest.raises(ParseError, match="tensor") as error:
        parse_module(source)
    offset = error.value.span.start
    assert source.index("[") < offset < source.index(">")


def test_comparison_tokens_still_parse_as_expressions():
    fn = parse_module("fn compare(tensor: int) -> bool { return tensor < 4 }\n").items[0]
    assert fn.body.body[0].value.op == "<"
