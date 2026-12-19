"""WHISP-434 acceptance: std.tensor autograd mini-engine.

Run: python tests/v02/test_whisp_434_autograd.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.autograd import Var, mse_loss, var  # noqa: E402


def flat(v):
    return v._flat


def numeric_grad(fn, xs, eps=1e-5):
    grads = []
    for i in range(len(xs)):
        xp, xm = list(xs), list(xs)
        xp[i] += eps
        xm[i] -= eps
        grads.append((fn(xp) - fn(xm)) / (2 * eps))
    return grads


def test_scalar_chain_rule():
    x = Var(3.0, requires_grad=True)
    y = x * x + x
    assert y.item() == 12.0 and y.grad_data is None
    y.backward()
    assert x.grad_data == 7.0
    # reuse accumulates (second backward adds again)
    y.backward()
    assert x.grad_data == 14.0
    x.zero_grad()
    assert x.grad_data is None


def test_pow_div_and_unary():
    x = Var(2.0, requires_grad=True)
    y = (x ** 3) / x + x.exp() - Var(4.0).log()
    y.backward()
    expected = 3 * 4.0 - 4.0 / 2.0 + math.exp(2.0)  # d(x^3/x)= d(x^2)=2x=4? recomputed below
    # exact: y = x^2 + e^x - log4 -> dy/dx = 2x + e^x = 4 + e^2
    assert abs(x.grad_data - (4.0 + math.exp(2.0))) < 1e-9, x.grad_data
    # relu / tanh / neg
    a = Var([-1.0, 2.0], requires_grad=True)
    (a.relu() * 2.0 + (-a)).sum().backward()
    assert a.grad_data == [-1.0, 1.0], a.grad_data  # relu' *2 -1: [-1, 2-1]
    b = Var(0.5, requires_grad=True)
    b.tanh().backward()
    assert abs(b.grad_data - (1 - math.tanh(0.5) ** 2)) < 1e-12


def test_elementwise_vector_grads_finite_diff():
    xs = [0.7, -1.2, 2.0]

    def f(v):
        t = Var(v)
        return ((t * t).exp() + t.log() if False else None) or \
            float((((t * t) + t) * (t - 1.0)).sum().item())

    xv = Var(xs, requires_grad=True)
    out = ((xv * xv + xv) * (xv - 1.0)).sum()
    out.backward()
    numeric = numeric_grad(f, xs)
    for got, want in zip(xv.grad_data, numeric):
        assert abs(got - want) < 1e-4, (xv.grad_data, numeric)


def test_matmul_grads_finite_diff():
    A = [[0.3, -0.8], [1.2, 0.5]]
    B = [[-0.4, 0.9], [0.2, -1.1]]

    def loss_of(av, bv):
        a = Var([[av[0], av[1]], [av[2], av[3]]])
        b = Var([[bv[0], bv[1]], [bv[2], bv[3]]])
        return float(((a @ b) * (a @ b)).sum().item())

    af, bf = [x for r in A for x in r], [x for r in B for x in r]
    av, bv = Var(A, requires_grad=True), Var(B, requires_grad=True)
    ((av @ bv) * (av @ bv)).sum().backward()
    for got, want in zip(av.grad_data and [x for r in av.grad_data for x in r],
                         numeric_grad(lambda v: loss_of(v, bf), af)):
        assert abs(got - want) < 1e-4, (av.grad_data, "A")
    for got, want in zip([x for r in bv.grad_data for x in r],
                         numeric_grad(lambda v: loss_of(af, v), bf)):
        assert abs(got - want) < 1e-4, (bv.grad_data, "B")


def test_sum_mean_axis_grads():
    x = Var([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    s0 = x.sum(axis=0)
    assert s0.data == [5.0, 7.0, 9.0]
    s0.sum().backward()
    assert x.grad_data == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    x.zero_grad()
    m = x.mean(axis=1)
    assert m.data == [2.0, 5.0]
    m.sum().backward()
    assert all(abs(v - 1 / 3) < 1e-12 for row in x.grad_data for v in row)
    x.zero_grad()
    assert x.mean().item() == 3.5
    x.mean().backward()
    assert all(abs(v - 1 / 6) < 1e-12 for row in x.grad_data for v in row)


def test_scalar_broadcast_grad_accumulates_to_scalar():
    s = Var(2.0, requires_grad=True)
    v = Var([1.0, 2.0, 3.0])
    (v * s + s).sum().backward()
    # d/ds sum(v*s + s) = sum(v) + 3 = 6 + 3
    assert s.grad_data == 9.0, s.grad_data


def test_linear_regression_training():
    X = Var([[1.0], [2.0], [3.0], [4.0]])
    Y = Var([[3.0], [5.0], [7.0], [9.0]])   # y = 2x + 1
    w = Var([[0.0]], requires_grad=True)
    b = Var([0.0], requires_grad=True)
    losses = []
    for _step in range(300):
        pred = X @ w + b
        loss = mse_loss(pred, Y)
        losses.append(loss.item())
        loss.backward()
        # manual SGD on flat grads via nested data round-trip
        w = Var([[w.data[0][0] - 0.05 * w.grad_data[0][0]]], requires_grad=True)
        b = Var([b.data[0] - 0.05 * b.grad_data[0]], requires_grad=True)
    assert losses[-1] < losses[0] and losses[-1] < 0.01, (losses[0], losses[-1])
    assert abs(w.data[0][0] - 2.0) < 0.05, w.data
    assert abs(b.data[0] - 1.0) < 0.05, b.data


def test_mlp_tiny_classification():
    # learn y = 1 iff x0 + x1 > 0 via one hidden tanh unit pair; just
    # require loss to strictly drop substantially from a fixed init.
    X = Var([[2.0, 1.0], [-1.0, -2.0], [1.0, -0.5], [-0.5, 1.0]])
    Y = Var([[1.0], [0.0], [1.0], [0.0]])
    w1 = Var([[0.5, -0.3], [0.2, 0.4]], requires_grad=True)
    b1 = Var([0.0, 0.0], requires_grad=True)
    w2 = Var([[0.6], [-0.4]], requires_grad=True)
    losses = []
    for _ in range(200):
        h = (X @ w1 + b1).tanh()
        out = h @ w2
        loss = mse_loss(out, Y)
        losses.append(loss.item())
        loss.backward()
        def step(p, lr=0.2):
            new = p.data
            if isinstance(new[0], list):
                return Var([[new[i][j] - lr * p.grad_data[i][j]
                             for j in range(len(new[i]))] for i in range(len(new))],
                           requires_grad=True)
            return Var([new[i] - lr * p.grad_data[i] for i in range(len(new))],
                       requires_grad=True)
        w1, b1, w2 = step(w1), step(b1), step(w2)
    assert losses[-1] < 0.3 * losses[0], (losses[0], losses[-1])


def test_errors_are_loud():
    for fn in (
        lambda: Var([[1.0], [2.0, 3.0]]),                       # ragged
        lambda: Var([1.0, 2.0]) + Var([1.0, 2.0, 3.0]),          # shape mismatch
        lambda: Var([1.0, 2.0]).backward(),                      # non-scalar no grad
        lambda: Var([[1.0]]) @ Var([[1.0, 2.0], [3.0, 4.0]]),     # matmul mismatch
        lambda: Var(2.0) ** Var(3.0),                            # Var exponent
        lambda: Var([1.0]).sum(axis=5),
        lambda: Var([-1.0]).log(),                               # math domain
    ):
        try:
            fn()
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError("expected ValueError/TypeError")


def test_requires_grad_propagation_and_const_ops():
    c = Var(2.0) * 3.0 + 1.0
    assert c.item() == 7.0 and not c.requires_grad
    x = Var(2.0, requires_grad=True)
    y = x + 1.0
    assert y.requires_grad
    assert (10.0 - x).item() == 8.0
    assert (12.0 / x).item() == 6.0
    z = 12.0 / x
    z.backward()
    assert abs(x.grad_data - (-12.0 / 4.0)) < 1e-12  # d/dx 12/x = -12/x^2


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-434 PASS: autograd mini-engine ({len(tests)} tests) - "
          "finite-diff verified grads, real training")
    print("WHISP434_AUTOGRAD_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
