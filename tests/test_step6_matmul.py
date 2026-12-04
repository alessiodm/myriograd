"""Step 6 — matrix multiplication (`a @ b`), 2-D operands only.

Hint: write down the shapes. If a is (n, k), b is (k, m) and out.grad is
(n, m), there is exactly one way to combine out.grad with a or b to get
something of shape (n, k) or (k, m).
"""

import numpy as np
import pytest


@pytest.mark.parametrize(
    "sa, sb",
    [
        ((4, 3), (3, 5)),
        ((1, 3), (3, 1)),
        ((5, 1), (1, 4)),
        ((3, 3), (3, 3)),
    ],
)
def test_matmul(compare, rng, sa, sb):
    compare(lambda a, b: a @ b, rng.normal(size=sa), rng.normal(size=sb))


def test_matmul_with_itself(compare, rng):
    compare(lambda a: a @ a, rng.normal(size=(3, 3)))


def test_linear_layer(compare, rng):
    # the bias add is where step 4's unbroadcast pays off
    def f(x, W, b):
        return (x @ W + b).relu().sum()

    compare(f, rng.normal(size=(8, 3)), rng.normal(size=(3, 4)), rng.normal(size=(4,)))


def test_two_layers(compare, rng):
    def f(x, W1, b1, W2, b2):
        h = (x @ W1 + b1).relu()
        return ((h @ W2 + b2) ** 2).mean()

    compare(
        f,
        rng.normal(size=(8, 2)),
        rng.normal(size=(2, 5)),
        rng.normal(size=(5,)),
        rng.normal(size=(5, 1)),
        rng.normal(size=(1,)),
    )
