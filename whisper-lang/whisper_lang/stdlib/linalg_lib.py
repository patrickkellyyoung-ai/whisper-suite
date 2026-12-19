"""WHISP-444: ``std.matrix`` -- dependency-free dense linear algebra.

Matrices are rectangular ``list[list[float]]`` (rows of equal length); vectors are flat
lists.  Every entry must be a finite real number.  All routines are written from scratch
with partial-pivoting Gaussian elimination -- no NumPy, no C extensions.

Provided: ``transpose``, ``matmul``, ``add``, ``sub``, ``scale``, ``identity``, ``zeros``,
``trace``, ``determinant``, ``solve`` (vector or matrix right-hand side), ``inverse``,
``rank``, ``lu`` (with row permutation), ``dot``, ``vector_norm`` and ``matrix_norm``
(``"fro"``/1/inf).

Bad input raises ``MatrixError`` with a machine-readable ``code`` (``empty``, ``ragged``,
``not_numeric``, ``not_finite``, ``dimensions``, ``square``, ``singular``, ``norm_order``).
"""
from __future__ import annotations

import math
from typing import Any

__all__ = ["MatrixError", "transpose", "matmul", "add", "sub", "scale", "identity", "zeros",
           "trace", "determinant", "solve", "inverse", "rank", "lu", "dot", "vector_norm",
           "matrix_norm", "shape", "is_square"]

_EPS = 1e-12


class MatrixError(ValueError):
    """Invalid matrix input or a numerically impossible operation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return "%s: %s" % (self.code, self.message)


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MatrixError("not_numeric", "%s is not a number (%s)" % (where, type(value).__name__))
    number = float(value)
    if not math.isfinite(number):
        raise MatrixError("not_finite", "%s is not finite" % where)
    return number


def _matrix(value: Any, name: str = "matrix") -> list[list[float]]:
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise MatrixError("empty", "%s must be a non-empty sequence of rows" % name)
    rows: list[list[float]] = []
    width: int | None = None
    for index, row in enumerate(value):
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise MatrixError("ragged", "%s row %d is not a non-empty sequence" % (name, index))
        parsed = [_number(item, "%s[%d][%d]" % (name, index, column))
                  for column, item in enumerate(row)]
        if width is None:
            width = len(parsed)
        elif len(parsed) != width:
            raise MatrixError("ragged", "%s row %d has length %d, expected %d"
                              % (name, index, len(parsed), width))
        rows.append(parsed)
    return rows


def _vector(value: Any, name: str = "vector") -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        raise MatrixError("empty", "%s must be a non-empty sequence" % name)
    return [_number(item, "%s[%d]" % (name, index)) for index, item in enumerate(value)]


def _square(value: Any, name: str = "matrix") -> list[list[float]]:
    rows = _matrix(value, name)
    if len(rows) != len(rows[0]):
        raise MatrixError("square", "%s must be square, got %dx%d"
                          % (name, len(rows), len(rows[0])))
    return rows


def _tolerance(rows: list[list[float]]) -> float:
    largest = max(abs(item) for row in rows for item in row)
    return _EPS * max(1.0, largest)


def shape(value: Any) -> tuple[int, int]:
    rows = _matrix(value)
    return len(rows), len(rows[0])


def is_square(value: Any) -> bool:
    rows = _matrix(value)
    return len(rows) == len(rows[0])


def transpose(value: Any) -> list[list[float]]:
    rows = _matrix(value)
    return [[rows[row][column] for row in range(len(rows))]
            for column in range(len(rows[0]))]


def matmul(left: Any, right: Any) -> list[list[float]]:
    a = _matrix(left, "left")
    b = _matrix(right, "right")
    if len(a[0]) != len(b):
        raise MatrixError("dimensions", "cannot multiply %dx%d by %dx%d"
                          % (len(a), len(a[0]), len(b), len(b[0])))
    result = []
    for row in a:
        line = []
        for column in range(len(b[0])):
            line.append(math.fsum(row[k] * b[k][column] for k in range(len(b))))
        result.append(line)
    return result


def add(left: Any, right: Any) -> list[list[float]]:
    a = _matrix(left, "left")
    b = _matrix(right, "right")
    if (len(a), len(a[0])) != (len(b), len(b[0])):
        raise MatrixError("dimensions", "cannot add %dx%d and %dx%d"
                          % (len(a), len(a[0]), len(b), len(b[0])))
    return [[a[r][c] + b[r][c] for c in range(len(a[0]))] for r in range(len(a))]


def sub(left: Any, right: Any) -> list[list[float]]:
    a = _matrix(left, "left")
    b = _matrix(right, "right")
    if (len(a), len(a[0])) != (len(b), len(b[0])):
        raise MatrixError("dimensions", "cannot subtract %dx%d and %dx%d"
                          % (len(a), len(a[0]), len(b), len(b[0])))
    return [[a[r][c] - b[r][c] for c in range(len(a[0]))] for r in range(len(a))]


def scale(factor: Any, value: Any) -> list[list[float]]:
    scalar = _number(factor, "factor")
    rows = _matrix(value)
    return [[scalar * item for item in row] for row in rows]


def identity(size: int) -> list[list[float]]:
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise MatrixError("dimensions", "identity size must be a positive integer")
    return [[1.0 if row == column else 0.0 for column in range(size)] for row in range(size)]


def zeros(rows: int, columns: int | None = None) -> list[list[float]]:
    for value in (rows, columns if columns is not None else rows):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise MatrixError("dimensions", "zeros dimensions must be positive integers")
    width = columns if columns is not None else rows
    return [[0.0] * width for _ in range(rows)]


def trace(value: Any) -> float:
    rows = _square(value)
    return math.fsum(rows[index][index] for index in range(len(rows)))


def _lu_decompose(rows: list[list[float]]) -> tuple[list[list[float]], list[list[float]], list[int]]:
    size = len(rows)
    a = [row[:] for row in rows]
    lower = identity(size)
    permutation = list(range(size))
    tolerance = _tolerance(rows)
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(a[row][column]))
        if abs(a[pivot][column]) <= tolerance:
            raise MatrixError("singular", "matrix is singular at column %d" % column)
        if pivot != column:
            a[column], a[pivot] = a[pivot], a[column]
            permutation[column], permutation[pivot] = permutation[pivot], permutation[column]
            for k in range(column):
                lower[column][k], lower[pivot][k] = lower[pivot][k], lower[column][k]
        for row in range(column + 1, size):
            factor = a[row][column] / a[column][column]
            lower[row][column] = factor
            for k in range(column, size):
                a[row][k] -= factor * a[column][k]
    upper = [[a[row][column] for column in range(size)] for row in range(size)]
    return lower, upper, permutation


def lu(value: Any) -> tuple[list[list[float]], list[list[float]], list[int]]:
    """Return ``(L, U, permutation)`` with ``L*U == P*A`` (``P`` applies ``permutation``)."""
    return _lu_decompose(_square(value))


def determinant(value: Any) -> float:
    rows = _square(value)
    size = len(rows)
    if size == 1:
        return rows[0][0]
    if size == 2:
        return rows[0][0] * rows[1][1] - rows[0][1] * rows[1][0]
    a = [row[:] for row in rows]
    tolerance = _tolerance(rows)
    result = 1.0
    sign = 1.0
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(a[row][column]))
        if abs(a[pivot][column]) <= tolerance:
            return 0.0
        if pivot != column:
            a[column], a[pivot] = a[pivot], a[column]
            sign = -sign
        result *= a[column][column]
        pivot_value = a[column][column]
        for row in range(column + 1, size):
            if a[row][column] == 0.0:
                continue
            factor = a[row][column] / pivot_value
            for k in range(column + 1, size):
                a[row][k] -= factor * a[column][k]
            a[row][column] = 0.0
    return sign * result


def solve(coefficients: Any, constants: Any) -> Any:
    """Solve ``A x = b``.

    ``constants`` may be a flat vector (returns a vector) or a matrix of column vectors
    (returns a matrix).  Raises ``MatrixError('singular')`` when ``A`` is numerically singular.
    """
    a = _square(coefficients, "coefficients")
    size = len(a)
    if isinstance(constants, (list, tuple)) and constants and isinstance(constants[0], (list, tuple)):
        right = _matrix(constants, "constants")
        if len(right) != size:
            raise MatrixError("dimensions", "constants has %d rows, expected %d" % (len(right), size))
        matrix_rhs = True
    else:
        right_vector = _vector(constants, "constants")
        if len(right_vector) != size:
            raise MatrixError("dimensions", "constants has length %d, expected %d"
                              % (len(right_vector), size))
        right = [[item] for item in right_vector]
        matrix_rhs = False

    tolerance = _tolerance(a)
    augmented = [a[row][:] + right[row][:] for row in range(size)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) <= tolerance:
            raise MatrixError("singular", "matrix is singular at column %d" % column)
        if pivot != column:
            augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        for row in range(column + 1, size):
            factor = augmented[row][column] / pivot_value
            if factor == 0.0:
                continue
            for k in range(column, size + len(right[0])):
                augmented[row][k] -= factor * augmented[column][k]
            augmented[row][column] = 0.0
    width = len(right[0])
    solution = [[0.0] * width for _ in range(size)]
    for row in range(size - 1, -1, -1):
        for column in range(width):
            total = augmented[row][size + column]
            for k in range(row + 1, size):
                total -= augmented[row][k] * solution[k][column]
            solution[row][column] = total / augmented[row][row]
    if matrix_rhs:
        return solution
    return [row[0] for row in solution]


def inverse(value: Any) -> list[list[float]]:
    rows = _square(value)
    return solve(rows, identity(len(rows)))


def rank(value: Any) -> int:
    rows = _matrix(value)
    a = [row[:] for row in rows]
    tolerance = _tolerance(rows)
    pivot_row = 0
    columns = len(a[0])
    for column in range(columns):
        pivot = max(range(pivot_row, len(a)), key=lambda row: abs(a[row][column]), default=-1)
        if pivot < 0 or abs(a[pivot][column]) <= tolerance:
            continue
        a[pivot_row], a[pivot] = a[pivot], a[pivot_row]
        pivot_value = a[pivot_row][column]
        for row in range(pivot_row + 1, len(a)):
            factor = a[row][column] / pivot_value
            if factor == 0.0:
                continue
            for k in range(column, columns):
                a[row][k] -= factor * a[pivot_row][k]
            a[row][column] = 0.0
        pivot_row += 1
        if pivot_row == len(a):
            break
    return pivot_row


def dot(left: Any, right: Any) -> float:
    a = _vector(left, "left")
    b = _vector(right, "right")
    if len(a) != len(b):
        raise MatrixError("dimensions", "dot needs equal lengths, got %d and %d" % (len(a), len(b)))
    return math.fsum(x * y for x, y in zip(a, b))


def vector_norm(value: Any, order: Any = 2) -> float:
    items = _vector(value)
    if order == "inf" or order == math.inf:
        return max(abs(item) for item in items)
    if order in (1, 2) or (isinstance(order, (int, float)) and order > 0):
        if order == 1:
            return math.fsum(abs(item) for item in items)
        if order == 2:
            return math.sqrt(math.fsum(item * item for item in items))
        return math.fsum(abs(item) ** order for item in items) ** (1.0 / order)
    raise MatrixError("norm_order", "unsupported vector norm order %r" % (order,))


def matrix_norm(value: Any, order: Any = "fro") -> float:
    rows = _matrix(value)
    if order in ("fro", "frobenius", 2):
        return math.sqrt(math.fsum(item * item for row in rows for item in row))
    if order == 1:
        return max(math.fsum(abs(rows[row][column]) for row in range(len(rows)))
                   for column in range(len(rows[0])))
    if order in ("inf", math.inf):
        return max(math.fsum(abs(item) for item in row) for row in rows)
    raise MatrixError("norm_order", "unsupported matrix norm order %r" % (order,))


def main() -> None:
    a = [[4.0, 1.0], [1.0, 3.0]]
    b = [1.0, 2.0]
    x = solve(a, b)
    residual = max(abs(a[r][0] * x[0] + a[r][1] * x[1] - b[r]) for r in range(2))
    if residual > 1e-12:
        raise SystemExit("solve residual too large: %r" % residual)
    if abs(determinant(a) - 11.0) > 1e-12:
        raise SystemExit("determinant mismatch")
    inv = inverse(a)
    product = matmul(a, inv)
    if max(abs(product[r][c] - (1.0 if r == c else 0.0)) for r in range(2) for c in range(2)) > 1e-12:
        raise SystemExit("inverse check failed")
    print("WHISP-444 MATRIX OK: solve/determinant/inverse verified (residual %.1e)" % residual)


if __name__ == "__main__":
    main()
