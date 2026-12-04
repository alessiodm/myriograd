from typing import override

import numpy as np
from myriograd.engine import Tensor


class Module:
    def zero_grad(self):
        for p in self.parameters():
            p.grad.fill(0)

    def parameters(self):
        return []


class Linear(Module):
    def __init__(self, nin, nout, nonlin=True):
        self.W = Tensor(np.random.uniform(-1, 1, size=(nin, nout)))
        self.b = Tensor(np.zeros(nout))
        self.nonlin = nonlin

    def __call__(self, x):
        lin = x @ self.W + self.b
        return lin.relu() if self.nonlin else lin

    @override
    def parameters(self):
        return [self.W, self.b]

    def __repr__(self):
        nin, nout = self.W.shape
        return f"Linear({nin}, {nout}, {'relu' if self.nonlin else 'linear'})"


class MLP(Module):
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [
            Linear(sz[i], sz[i + 1], nonlin=i != len(nouts) - 1)
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    @override
    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"
