"""Verify exact visible locations and actual errors from real Whisper source."""
from shape_diagnostics import diagnose_tensor_source, render_diagnostic


def test_matmul_shape_mismatch_points_to_expression_not_signature():
    source = (
        "fn work(a: tensor<f64, [2, 3]>, b: tensor<f64, [4, 2]>) {\n"
        "    return a @ b\n}"
    )
    (diagnostic,) = diagnose_tensor_source(source)
    output = render_diagnostic(source, diagnostic)
    message, code_line, underline, expected, actual = output.splitlines()
    assert message.startswith("2:12: E_TENSOR_SHAPE:")
    assert "3 versus 4" in message
    assert code_line == "    return a @ b" and underline == " " * 11 + "^" * 5
    assert "compatible tensor operands" in expected
    assert "tensor<f64, [2, 3]>,tensor<f64, [4, 2]>" in actual


def test_nested_failure_does_not_duplicate_cascaded_diagnostics():
    source = (
        "fn work(a: tensor<f64, [2, 3]>, b: tensor<f64, [4, 2]>) {\n"
        "    return (a @ b) + b\n}"
    )
    (diagnostic,) = diagnose_tensor_source(source)
    assert diagnostic.span.col == 12 and diagnostic.span.end_col == 19
    assert render_diagnostic(source, diagnostic).splitlines()[2] == " " * 11 + "^" * 7


def test_valid_broadcast_with_let_and_return_is_clean():
    source = (
        "fn work(a: tensor<f64, [2, 3]>, b: tensor<f64, [3]>) "
        "-> tensor<f64, [2, 3]>:\n"
        "    let combined = a + b\n"
        "    return combined\n"
    )
    assert not diagnose_tensor_source(source)
