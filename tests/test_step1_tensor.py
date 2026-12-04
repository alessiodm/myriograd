"""Step 1 — the Tensor container.

Goal: a Tensor wraps a float64 numpy array (`data`) and a gradient array of
the same shape (`grad`), initialised to zeros. Nothing else yet.
"""

import numpy as np
import pytest

from myriograd.engine import Tensor


@pytest.mark.parametrize(
    "value, shape",
    [
        (3.0, ()),
        (3, ()),
        ([1, 2, 3], (3,)),
        ([[1.0, 2.0], [3.0, 4.0]], (2, 2)),
        (np.arange(6).reshape(2, 3), (2, 3)),
    ],
)
def test_construction(value, shape):
    t = Tensor(value)
    assert isinstance(t.data, np.ndarray)
    assert t.data.dtype == np.float64, "always store float64, even for int input"
    assert t.data.shape == shape
    np.testing.assert_array_equal(t.data, np.asarray(value, dtype=np.float64))


def test_shape_property():
    t = Tensor(np.zeros((4, 3)))
    assert t.shape == (4, 3)
    assert Tensor(1.0).shape == ()


def test_grad_is_zeros_like_data():
    t = Tensor([[1.0, 2.0, 3.0]])
    assert isinstance(t.grad, np.ndarray)
    assert t.grad.shape == t.data.shape
    assert t.grad.dtype == np.float64
    np.testing.assert_array_equal(t.grad, 0.0)


def test_grad_and_data_are_separate_arrays():
    t = Tensor([1.0, 2.0])
    t.grad += 5.0
    np.testing.assert_array_equal(t.data, [1.0, 2.0])


def test_does_not_alias_input_array():
    a = np.array([1.0, 2.0, 3.0])
    t = Tensor(a)
    a[0] = 100.0
    assert t.data[0] == 1.0, "Tensor should own a copy of its data"


def test_repr():
    assert "Tensor" in repr(Tensor([1.0, 2.0]))
