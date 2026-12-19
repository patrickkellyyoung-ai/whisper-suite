"""Exercise tensor inference via Whisper's existing static checker."""
from whisper_lang.sema.typecheck import SourceSpan, StaticTypeChecker, TypeEnv


def check(op, left, right):
    env = TypeEnv()
    env.vars.update(a=left, b=right)
    checker = StaticTypeChecker()
    span = SourceSpan(6, 12, 17)
    inferred = checker.check_expr(
        {"kind": "binop", "op": op, "left": {"kind": "var", "name": "a"},
         "right": {"kind": "var", "name": "b"}, "span": span},
        env,
    )
    return inferred, checker.diagnostics, span


def test_tensor_broadcast_propagates_rank_and_symbolic_dimensions():
    actual, diagnostics, _ = check("+", "tensor<f32, [B, 1, 0]>", "tensor<f32, [5, 1]>")
    assert actual == "tensor<f32, [B, 5, 0]>"
    assert not diagnostics


def test_batched_matmul_and_dot_result_ranks():
    actual, diagnostics, _ = check("@", "tensor<f32, [B, 4, 8]>", "tensor<f32, [8, 2]>")
    assert actual == "tensor<f32, [B, 4, 2]>" and not diagnostics
    actual, diagnostics, _ = check("@", "tensor<f32, [8]>", "tensor<f32, [8]>")
    assert actual == "tensor<f32, []>" and not diagnostics


def test_mismatched_axes_and_rank_report_original_expression_span():
    inferred, diagnostics, span = check("@", "tensor<f32, [4, 7]>", "tensor<f32, [8, 2]>")
    assert inferred == "error" and diagnostics[0].span == span
    assert diagnostics[0].code == "E_TENSOR_SHAPE"
    assert "7 versus 8" in diagnostics[0].message
    inferred, diagnostics, _ = check("@", "tensor<f32, []>", "tensor<f32, [8]>")
    assert inferred == "error" and "rank at least one" in diagnostics[0].message
