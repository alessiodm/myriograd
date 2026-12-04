"""Step 3 — backward() for the step-2 ops (still same-shape, no scalars).

Goal: each op attaches a `_backward` closure; `backward()` topologically
sorts the graph, seeds the output gradient with ones, and runs the closures
in reverse order. Gradients are compared against PyTorch.
"""

import numpy as np
import pytest

from myriograd.engine import Tensor

SHAPE = (3, 4)


def test_backward_seeds_output_with_ones(rng):
    a, b = Tensor(rng.normal(size=SHAPE)), Tensor(rng.normal(size=SHAPE))
    out = a + b
    out.backward()
    np.testing.assert_array_equal(out.grad, np.ones(SHAPE))


def test_add(compare, rng):
    compare(lambda a, b: a + b, rng.normal(size=SHAPE), rng.normal(size=SHAPE))


def test_mul(compare, rng):
    compare(lambda a, b: a * b, rng.normal(size=SHAPE), rng.normal(size=SHAPE))


@pytest.mark.parametrize("k", [2, 3, -1, 0.5, -1.5])
def test_pow(compare, rng, k):
    positive = rng.uniform(0.5, 2.0, size=SHAPE)  # so fractional powers are defined
    compare(lambda a: a**k, positive)


def test_relu(compare, rng):
    compare(lambda a: a.relu(), rng.normal(size=SHAPE))


def test_reuse_mul_accumulates(compare, rng):
    # d(a*a)/da = 2a: both "sides" of the mul must ADD into a.grad
    compare(lambda a: a * a, rng.normal(size=SHAPE))


def test_reuse_add_accumulates(compare, rng):
    compare(lambda a: a + a, rng.normal(size=SHAPE))


def test_diamond(compare, rng):
    # a feeds b and c, which both feed d: a's grad comes from two paths
    def f(a):
        b = a * a
        c = a + b
        return (b * c).relu()

    compare(f, rng.normal(size=SHAPE))


def test_long_chain(compare, rng):
    def f(a, b):
        out = a
        for _ in range(30):
            out = out * b + a
        return out

    compare(f, rng.uniform(-0.5, 0.5, size=SHAPE), rng.uniform(-0.9, 0.9, size=SHAPE))


def test_composite(compare, rng):
    def f(a, b, c):
        h = (a * b + c).relu()
        return h * h * a + b**2

    compare(f, *(rng.normal(size=SHAPE) for _ in range(3)))
