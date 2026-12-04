"""Step 4 — broadcasting, scalars, and the derived ops.

Goal:
  * `unbroadcast(grad, shape)` in myriograd.engine: sum `grad` down to `shape`,
    undoing numpy broadcasting.
  * `+` and `*` work for operands of different (broadcastable) shapes, and
    gradients come back in each operand's ORIGINAL shape.
  * Plain Python numbers work on either side (`a + 2`, `2 * a`, ...).
  * Derived ops: `-a`, `a - b`, `a / b` and their reflected versions.

Hint: `a * 2` wraps 2 as a shape-() Tensor, so its gradient needs unbroadcast
too. That's why scalars live in this step and not in step 3.
"""

import numpy as np
import pytest

from myriograd.engine import Tensor, unbroadcast


# ---------------------------------------------------------------- unbroadcast

@pytest.mark.parametrize(
    "grad_shape, target_shape",
    [
        ((4, 3), (4, 3)),  # nothing to do
        ((4, 3), (3,)),  # leading axis added by broadcasting
        ((4, 3), (1, 3)),  # size-1 axis stretched
        ((4, 3), (4, 1)),
        ((4, 3), ()),  # scalar
        ((2, 4, 3), (4, 1)),  # both rules at once
        ((2, 4, 3), (1, 1, 1)),
        ((5, 2, 3), (3,)),  # two leading axes added
        ((2, 3, 4, 5), (4, 5)),
        ((2, 2, 2, 2), (2, 2)),  # same sizes everywhere: summing the wrong axis goes unnoticed by shape
        ((2, 3, 4, 5), (3, 1, 1)),
    ],
)
def test_unbroadcast(rng, grad_shape, target_shape):
    grad = rng.normal(size=grad_shape)
    out = unbroadcast(grad, target_shape)
    assert np.shape(out) == target_shape

    # reference: the gradient of sum(broadcast_to(x, grad_shape) * grad) w.r.t. x
    ndiff = len(grad_shape) - len(target_shape)
    expected = grad.sum(axis=tuple(range(ndiff))) if ndiff else grad
    axes = tuple(i for i, n in enumerate(target_shape) if n == 1)
    expected = expected.sum(axis=axes, keepdims=True) if axes else expected
    np.testing.assert_allclose(out, expected)


# ------------------------------------------------------- tensor-tensor shapes

SHAPE_PAIRS = [
    ((4, 3), (3,)),
    ((3,), (4, 3)),
    ((4, 3), (4, 1)),
    ((4, 1), (1, 3)),
    ((2, 1, 3), (4, 1)),
    ((4, 3), ()),
    ((2, 5, 3), (3,)),
]


@pytest.mark.parametrize("sa, sb", SHAPE_PAIRS)
def test_add_broadcast(compare, rng, sa, sb):
    compare(lambda a, b: a + b, rng.normal(size=sa), rng.normal(size=sb))


@pytest.mark.parametrize("sa, sb", SHAPE_PAIRS)
def test_mul_broadcast(compare, rng, sa, sb):
    compare(lambda a, b: a * b, rng.normal(size=sa), rng.normal(size=sb))


# ------------------------------------------------------------------- scalars

SCALAR_FNS = {
    "a + 2": lambda a: a + 2,
    "2 + a": lambda a: 2 + a,
    "a * 3": lambda a: a * 3,
    "3 * a": lambda a: 3 * a,
    "-a": lambda a: -a,
    "a - 1": lambda a: a - 1,
    "1 - a": lambda a: 1 - a,
    "a / 2": lambda a: a / 2,
    "2 / a": lambda a: 2 / a,
}


@pytest.mark.parametrize("name", SCALAR_FNS)
def test_scalar_ops(compare, rng, name):
    compare(SCALAR_FNS[name], rng.uniform(0.5, 2.0, size=(4, 3)))


# ------------------------------------------------------------ derived ops

@pytest.mark.parametrize("sa, sb", [((4, 3), (4, 3)), ((4, 3), (3,)), ((4, 1), (1, 3))])
def test_sub(compare, rng, sa, sb):
    compare(lambda a, b: a - b, rng.normal(size=sa), rng.normal(size=sb))


@pytest.mark.parametrize("sa, sb", [((4, 3), (4, 3)), ((4, 3), (3,)), ((4, 1), (1, 3))])
def test_div(compare, rng, sa, sb):
    compare(lambda a, b: a / b, rng.normal(size=sa), rng.uniform(0.5, 2.0, size=sb))


def test_broadcast_composite(compare, rng):
    # a tiny "layer": per-column scale and shift, then relu, then a scalar op
    def f(x, w, b):
        return 1 - (x * w + b).relu() / 2

    compare(f, rng.normal(size=(5, 3)), rng.normal(size=(3,)), rng.normal(size=(1, 3)))


# ------------------------------------------- micrograd's own tests, as tensors
# Ported from micrograd/test/test_engine.py; every value here has shape ().

def test_micrograd_sanity_check(compare):
    def f(x):
        z = 2 * x + 2 + x
        q = z.relu() + z * x
        h = (z * z).relu()
        return h + q + q * x

    compare(f, np.array(-4.0))


def test_micrograd_more_ops(compare):
    def f(a, b):
        c = a + b
        d = a * b + b**3
        c += c + 1
        c += 1 + c + (-a)
        d += d * 2 + (b + a).relu()
        d += 3 * d + (b - a).relu()
        e = c - d
        f_ = e**2
        g = f_ / 2.0
        g += 10.0 / f_
        return g

    compare(f, np.array(-4.0), np.array(2.0), atol=1e-6)
