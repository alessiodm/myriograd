"""Step 5 — reductions: `sum` and `mean`.

API (numpy-style, like PyTorch's but with numpy names):
    t.sum(axis=None, keepdims=False)
    t.mean(axis=None, keepdims=False)
`axis` may be None, an int (possibly negative) or a tuple of ints.

Think about it: what does the forward pass of `sum` remove, and what must the
backward pass therefore put back? Compare with what unbroadcast does.
"""

import numpy as np
import pytest

from myriograd.engine import Tensor

# (myriograd kwargs, equivalent torch kwargs)
CASES = [
    ({}, {}),
    ({"axis": 0}, {"dim": 0}),
    ({"axis": 1}, {"dim": 1}),
    ({"axis": -1}, {"dim": -1}),
    ({"axis": 0, "keepdims": True}, {"dim": 0, "keepdim": True}),
    ({"axis": 1, "keepdims": True}, {"dim": 1, "keepdim": True}),
    ({"axis": (0, 2)}, {"dim": (0, 2)}),
    ({"axis": (0, 2), "keepdims": True}, {"dim": (0, 2), "keepdim": True}),
]


def _ids(cases):
    return [str(kw) for kw, _ in cases]


@pytest.mark.parametrize("kw, tkw", CASES, ids=_ids(CASES))
def test_sum(compare, rng, kw, tkw):
    compare(lambda a: a.sum(**kw), rng.normal(size=(2, 3, 4)), torch_fn=lambda a: a.sum(**tkw))


@pytest.mark.parametrize("kw, tkw", CASES, ids=_ids(CASES))
def test_mean(compare, rng, kw, tkw):
    compare(lambda a: a.mean(**kw), rng.normal(size=(2, 3, 4)), torch_fn=lambda a: a.mean(**tkw))


def test_sum_returns_scalar_tensor():
    s = Tensor([[1.0, 2.0], [3.0, 4.0]]).sum()
    assert isinstance(s, Tensor)
    assert s.shape == ()
    assert s.data == 10.0


def test_dot_product_style(compare, rng):
    compare(lambda a, b: (a * b).sum(), rng.normal(size=(5,)), rng.normal(size=(5,)))


def test_mean_squared_error(compare, rng):
    compare(lambda p, y: ((p - y) ** 2).mean(), rng.normal(size=(8, 1)), rng.normal(size=(8, 1)))


def test_centering_keepdims(compare, rng):
    # subtract the row mean (keepdims makes the broadcast line up)
    def f(x):
        return ((x - x.mean(axis=1, keepdims=True)) ** 2).sum()

    def tf(x):
        return ((x - x.mean(dim=1, keepdim=True)) ** 2).sum()

    compare(f, rng.normal(size=(4, 3)), torch_fn=tf)


def test_centering_no_keepdims(compare, rng):
    # column mean has shape (3,), which broadcasts against (4, 3) on its own
    def f(x):
        return ((x - x.mean(axis=0)) ** 2).mean()

    def tf(x):
        return ((x - x.mean(dim=0)) ** 2).mean()

    compare(f, rng.normal(size=(4, 3)), torch_fn=tf)
