"""Step 8 — end to end: train a small MLP with SGD.

This is the training loop from micrograd's demo.ipynb (max-margin loss + L2
regularisation), but on a whole batch at once instead of one Value at a time.
If steps 1–7 pass, this should pass with no new code. It's a preview of the
notebook.
"""

import random

import numpy as np

from myriograd.engine import Tensor
from myriograd.nn import MLP


def make_xor(n=100, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 2))
    X = X[np.abs(X).min(axis=1) > 0.1]  # keep points away from the boundary
    y = np.sign(X[:, 0] * X[:, 1]).reshape(-1, 1)  # labels in {-1, +1}
    return X, y


def loss_fn(model, X, y, alpha=1e-4):
    scores = model(Tensor(X))
    data_loss = (1 - Tensor(y) * scores).relu().mean()  # SVM max-margin
    reg_loss = alpha * sum((p * p).sum() for p in model.parameters())
    accuracy = np.mean((scores.data > 0) == (y > 0))
    return data_loss + reg_loss, accuracy


def test_training_learns_xor():
    np.random.seed(1337)
    random.seed(1337)
    X, y = make_xor()
    model = MLP(2, [16, 16, 1])

    first_loss, _ = loss_fn(model, X, y)
    for step in range(200):
        loss, acc = loss_fn(model, X, y)
        model.zero_grad()
        loss.backward()
        lr = 1.0 - 0.9 * step / 200
        for p in model.parameters():
            p.data -= lr * p.grad

    assert loss.shape == ()
    assert loss.data < first_loss.data, "loss should go down"
    assert acc >= 0.9, f"accuracy after training is only {acc:.2f}"
