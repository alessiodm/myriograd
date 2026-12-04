"""Shared test helpers.

The `compare` fixture is the workhorse: it runs the same expression through
myriograd and through PyTorch, then checks that the forward values AND the
gradients of every input agree.
"""

import numpy as np
import pytest
import torch

from myriograd.engine import Tensor


def _compare(fn, *arrays, torch_fn=None, atol=1e-10):
    """Evaluate `fn` on myriograd Tensors and `torch_fn` (default: `fn`) on
    torch tensors built from the same numpy `arrays`, call backward on both,
    and assert that outputs and input gradients match.

    myriograd's `backward()` seeds the output gradient with ones, which is
    the same as torch's `out.backward(torch.ones_like(out))`.
    """
    torch_fn = torch_fn or fn
    xs = [Tensor(a) for a in arrays]
    ts = [torch.tensor(np.asarray(a, dtype=np.float64), requires_grad=True) for a in arrays]

    out = fn(*xs)
    out_t = torch_fn(*ts)

    assert isinstance(out, Tensor), f"expected a Tensor, got {type(out).__name__}"
    assert out.shape == tuple(out_t.shape), f"output shape {out.shape} != torch {tuple(out_t.shape)}"
    np.testing.assert_allclose(out.data, out_t.detach().numpy(), atol=atol, err_msg="forward value")

    out.backward()
    out_t.backward(torch.ones_like(out_t))

    for i, (x, t) in enumerate(zip(xs, ts)):
        expected = np.zeros_like(x.data) if t.grad is None else t.grad.numpy()
        assert x.grad.shape == x.data.shape, (
            f"input {i}: grad shape {x.grad.shape} != data shape {x.data.shape}"
        )
        np.testing.assert_allclose(x.grad, expected, atol=atol, err_msg=f"gradient of input {i}")
    return xs, out


@pytest.fixture
def compare():
    return _compare


@pytest.fixture
def rng():
    return np.random.default_rng(0)
