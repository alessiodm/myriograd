"""Step 2 — elementwise ops, forward pass only, same-shape operands.

Goal: `a + b`, `a * b`, `a ** k` (k is a plain int/float) and `a.relu()`
return NEW Tensors with the right values, and remember where they came from
(children + op) so that backward can be added in step 3.

Both operands are Tensors of the same shape here. Scalars and broadcasting
come in step 4.
"""

import numpy as np

from myriograd.engine import Tensor


A = np.array([[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]])
B = np.array([[0.5, 1.5, -2.5], [3.5, -4.5, 5.5]])


def test_add():
    out = Tensor(A) + Tensor(B)
    assert isinstance(out, Tensor)
    np.testing.assert_allclose(out.data, A + B)


def test_mul():
    out = Tensor(A) * Tensor(B)
    assert isinstance(out, Tensor)
    np.testing.assert_allclose(out.data, A * B)


def test_pow():
    np.testing.assert_allclose((Tensor(A) ** 2).data, A**2)
    np.testing.assert_allclose((Tensor(A) ** 3).data, A**3)
    np.testing.assert_allclose((Tensor(np.abs(A)) ** 0.5).data, np.abs(A) ** 0.5)
    np.testing.assert_allclose((Tensor(A) ** -1).data, 1.0 / A)


def test_relu():
    out = Tensor(A).relu()
    assert isinstance(out, Tensor)
    np.testing.assert_allclose(out.data, np.maximum(A, 0.0))


def test_ops_do_not_mutate_inputs():
    a, b = Tensor(A), Tensor(B)
    _ = (a * b + a) ** 2
    _ = a.relu()
    np.testing.assert_array_equal(a.data, A)
    np.testing.assert_array_equal(b.data, B)


def test_result_has_fresh_zero_grad():
    out = Tensor(A) * Tensor(B)
    assert out.grad.shape == A.shape
    np.testing.assert_array_equal(out.grad, 0.0)


def test_chained_expression():
    a, b = Tensor(A), Tensor(B)
    out = (a * b + a).relu() ** 2
    np.testing.assert_allclose(out.data, np.maximum(A * B + A, 0.0) ** 2)
