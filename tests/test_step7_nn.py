"""Step 7 — myriograd.nn: Module, Linear, MLP.

API (mirrors micrograd's nn.py, but a layer is one matmul instead of a list
of Neurons):

    Module
        parameters() -> list[Tensor]    # [] for the base class
        zero_grad()                     # reset every parameter's grad to 0

    Linear(nin, nout, nonlin=True)      # a Module
        parameters() -> [W, b]          # W: (nin, nout), b: (nout,)
        __call__(x)                     # x: (batch, nin) -> (batch, nout)
                                        # x @ W + b, then relu if nonlin

    MLP(nin, nouts)                     # a Module, e.g. MLP(2, [16, 16, 1])
        parameters() -> [W1, b1, W2, b2, ...]   # in layer order
        __call__(x)                     # relu on every layer except the last
"""

import numpy as np
import pytest
import torch

from myriograd.engine import Tensor
from myriograd.nn import MLP, Linear, Module


def test_module_base():
    m = Module()
    assert list(m.parameters()) == []
    m.zero_grad()  # must not crash


def test_linear_parameters():
    layer = Linear(3, 4)
    params = layer.parameters()
    assert len(params) == 2
    W, b = params
    assert isinstance(W, Tensor) and isinstance(b, Tensor)
    assert W.shape == (3, 4)
    assert b.shape == (4,)
    assert np.any(W.data != 0), "weights must be randomly initialised (symmetry breaking)"


def test_parameters_are_the_same_objects_every_call():
    # otherwise an optimizer step on parameters() would update copies
    layer = Linear(3, 4)
    assert all(p is q for p, q in zip(layer.parameters(), layer.parameters()))


@pytest.mark.parametrize("nonlin", [True, False])
def test_linear_forward(rng, nonlin):
    layer = Linear(3, 4, nonlin=nonlin)
    W, b = layer.parameters()
    x = rng.normal(size=(5, 3))
    out = layer(Tensor(x))
    expected = x @ W.data + b.data
    if nonlin:
        expected = np.maximum(expected, 0.0)
    assert out.shape == (5, 4)
    np.testing.assert_allclose(out.data, expected)


def test_mlp_structure():
    model = MLP(2, [16, 8, 1])
    shapes = [p.shape for p in model.parameters()]
    assert shapes == [(2, 16), (16,), (16, 8), (8,), (8, 1), (1,)]


def test_mlp_matches_torch(rng):
    model = MLP(3, [5, 4, 2])
    x = rng.normal(size=(6, 3))

    out = model(Tensor(x))
    loss = (out * out).sum()
    loss.backward()

    # same network in torch, built from our parameters
    tparams = [torch.tensor(p.data, requires_grad=True) for p in model.parameters()]
    h = torch.tensor(x)
    n_layers = len(tparams) // 2
    for i in range(n_layers):
        h = h @ tparams[2 * i] + tparams[2 * i + 1]
        if i < n_layers - 1:
            h = h.relu()
    tloss = (h * h).sum()
    tloss.backward()

    np.testing.assert_allclose(out.data, h.detach().numpy(), atol=1e-10)
    for p, tp in zip(model.parameters(), tparams):
        np.testing.assert_allclose(p.grad, tp.grad.numpy(), atol=1e-10)


def test_zero_grad(rng):
    model = MLP(3, [4, 1])
    model(Tensor(rng.normal(size=(5, 3)))).sum().backward()
    assert any(np.any(p.grad != 0) for p in model.parameters())
    model.zero_grad()
    for p in model.parameters():
        assert p.grad.shape == p.data.shape
        np.testing.assert_array_equal(p.grad, 0.0)
