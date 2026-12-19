"""Acceptance tests for WHISP-444: ``std.matrix`` linear algebra."""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.linalg_lib import (  # noqa: E402
    MatrixError,
    add,
    determinant,
    dot,
    identity,
    inverse,
    is_square,
    lu,
    matmul,
    matrix_norm,
    rank,
    scale,
    shape,
    solve,
    sub,
    trace,
    transpose,
    vector_norm,
    zeros,
)


def _assert_close(actual, expected, tol=1e-9):
    assert abs(actual - expected) <= tol, "%r != %r" % (actual, expected)


def _assert_matrix_close(actual, expected, tol=1e-9):
    assert len(actual) == len(expected) and all(len(row) == len(want) for row, want in zip(actual, expected))
    for row, want in zip(actual, expected):
        for got, value in zip(row, want):
            _assert_close(got, value, tol)


def _hilbert(size):
    return [[1.0 / (row + column + 1) for column in range(size)] for row in range(size)]


def _smooth(size, seed):
    return [[math.sin(seed + row * 7 + column * 3) + (3 if row == column else 0)
             for column in range(size)] for row in range(size)]


def test_shapes_transpose_and_construction():
    a = [[1, 2, 3], [4, 5, 6]]
    assert shape(a) == (2, 3)
    assert transpose(a) == [[1, 4], [2, 5], [3, 6]]
    assert is_square(a) is False and is_square([[1, 2], [3, 4]]) is True
    assert identity(3) == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    assert zeros(2, 3) == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert zeros(2) == [[0.0, 0.0], [0.0, 0.0]]


def test_arithmetic_matches_hand_computed_values():
    a = [[1, 2], [3, 4]]
    b = [[5, 6], [7, 8]]
    assert matmul(a, b) == [[19.0, 22.0], [43.0, 50.0]]
    assert matmul(a, identity(2)) == [[1.0, 2.0], [3.0, 4.0]]
    assert add(a, b) == [[6.0, 8.0], [10.0, 12.0]]
    assert sub(b, a) == [[4.0, 4.0], [4.0, 4.0]]
    assert scale(2, a) == [[2.0, 4.0], [6.0, 8.0]]
    assert trace(a) == 5.0
    assert dot([1, 2, 3], [4, 5, 6]) == 32.0
    tall = [[1, 2, 3], [4, 5, 6]]
    fact = [[1, 2], [3, 4], [5, 6]]
    assert matmul(tall, fact) == [[22.0, 28.0], [49.0, 64.0]]


def test_determinant_known_values_and_singularity():
    assert determinant([[7]]) == 7.0
    assert determinant([[1, 2], [3, 4]]) == -2.0
    assert determinant([[2, 0, 0], [0, 3, 0], [0, 0, 4]]) == 24.0
    assert determinant([[1, 2, 3], [0, 4, 5], [1, 0, 6]]) == 22.0
    assert determinant([[1, 2], [2, 4]]) == 0.0
    assert determinant([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == 0.0
    swap = determinant([[0, 1], [1, 0]])
    assert swap == -1.0
    for size in (4, 5):
        matrix = _smooth(size, seed=1.0)
        _assert_close(determinant(matrix) * determinant(inverse(matrix)), 1.0, 1e-6)


def test_determinant_is_multiplicative():
    left = _smooth(4, 0.5)
    right = _smooth(4, 2.0)
    _assert_close(determinant(matmul(left, right)),
                  determinant(left) * determinant(right), 1e-6)


def test_solve_vector_and_matrix_rhs():
    a = [[4.0, 1.0], [1.0, 3.0]]
    x = solve(a, [1.0, 2.0])
    _assert_matrix_close([x], [[1.0 / 11.0, 7.0 / 11.0]])
    residual = [sum(a[r][c] * x[c] for c in range(2)) - b for r, b in enumerate([1.0, 2.0])]
    _assert_close(max(abs(value) for value in residual), 0.0, 1e-12)

    multiple = solve([[2, 0], [0, 4]], [[2, 4], [4, 8]])
    _assert_matrix_close(multiple, [[1.0, 2.0], [1.0, 2.0]])

    for size in (3, 6):
        matrix = _smooth(size, seed=0.25)
        rhs = [math.cos(index) for index in range(size)]
        solution = solve(matrix, rhs)
        for row in range(size):
            _assert_close(sum(matrix[row][c] * solution[c] for c in range(size)), rhs[row], 1e-8)


def test_solve_inverse_and_rank_deficiencies():
    with pytest.raises(MatrixError) as error:
        solve([[1, 2], [2, 4]], [1, 1])
    assert error.value.code == "singular"
    with pytest.raises(MatrixError):
        inverse([[1, 2], [2, 4]])
    with pytest.raises(MatrixError):
        solve([[1, 2, 3], [4, 5, 6]], [1, 1])
    with pytest.raises(MatrixError):
        solve([[1, 2], [3, 4]], [1, 2, 3])
    with pytest.raises(MatrixError):
        determinant([[1, 2, 3], [4, 5, 6]])


def test_inverse_round_trip_on_hilbert_matrix():
    for size in (2, 4, 6):
        matrix = _hilbert(size)
        product = matmul(matrix, inverse(matrix))
        for row in range(size):
            for column in range(size):
                _assert_close(product[row][column], 1.0 if row == column else 0.0, 1e-6)


def test_rank_variants():
    assert rank(identity(4)) == 4
    assert rank([[1, 2], [2, 4]]) == 1
    assert rank([[0, 0], [0, 0]]) == 0
    assert rank([[1, 2, 3], [2, 4, 6], [1, 1, 1]]) == 2
    assert rank([[1, 2, 3], [0, 1, 0]]) == 2
    assert rank([[1, 0], [0, 1], [1, 1]]) == 2


def test_lu_decomposition_reconstructs_matrix():
    for matrix in (_smooth(3, 1.5), [[0.0, 2.0], [1.0, 3.0]], _hilbert(4)):
        lower, upper, permutation = lu(matrix)
        size = len(matrix)
        for row in range(size):
            for column in range(size):
                if column > row:
                    assert abs(lower[row][column]) <= 1e-12
                if column < row:
                    assert abs(upper[row][column]) <= 1e-12
        rebuilt = matmul(lower, upper)
        for row in range(size):
            for column in range(size):
                _assert_close(rebuilt[row][column], matrix[permutation[row]][column], 1e-9)


def test_norms():
    _assert_close(vector_norm([3, 4]), 5.0)
    _assert_close(vector_norm([3, 4], 1), 7.0)
    _assert_close(vector_norm([-3, 4], "inf"), 4.0)
    _assert_close(vector_norm([1, 2, 2], 3), 17.0 ** (1.0 / 3.0))
    matrix = [[1, -2], [3, 4]]
    _assert_close(matrix_norm(matrix, "fro"), math.sqrt(30.0))
    _assert_close(matrix_norm(matrix, 1), 6.0)
    _assert_close(matrix_norm(matrix, "inf"), 7.0)
    with pytest.raises(MatrixError) as error:
        vector_norm([1, 2], -1)
    assert error.value.code == "norm_order"
    with pytest.raises(MatrixError):
        matrix_norm(matrix, 7)


def test_dimension_and_validation_errors():
    with pytest.raises(MatrixError) as error:
        matmul([[1, 2]], [[1, 2]])
    assert error.value.code == "dimensions"
    with pytest.raises(MatrixError):
        add([[1, 2]], [[1], [2]])
    with pytest.raises(MatrixError) as error:
        dot([1, 2], [1, 2, 3])
    assert error.value.code == "dimensions"
    with pytest.raises(MatrixError):
        transpose([])
    with pytest.raises(MatrixError) as error:
        transpose([[1, 2], [3]])
    assert error.value.code == "ragged"
    with pytest.raises(MatrixError) as error:
        transpose([[1, "x"]])
    assert error.value.code == "not_numeric"
    with pytest.raises(MatrixError) as error:
        transpose([[True]])
    assert error.value.code == "not_numeric"
    with pytest.raises(MatrixError) as error:
        transpose([[math.inf]])
    assert error.value.code == "not_finite"
    with pytest.raises(MatrixError):
        identity(0)
    with pytest.raises(MatrixError):
        zeros(0, 2)
    with pytest.raises(MatrixError) as error:
        trace([[1, 2, 3], [4, 5, 6]])
    assert error.value.code == "square"


def main() -> None:
    checks = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for check in checks:
        check()
    print("WHISP-444 MATRIX TESTS PASSED (%d tests)" % len(checks))


if __name__ == "__main__":
    main()
