import numpy as np


def unbroadcast(grad, shape):
    """Sum grad down to shape, undoing numpy broadcasting."""
    while grad.ndim > len(shape):
        # Removing left-most dimensions.
        grad = grad.sum(axis=0, keepdims=False)
    for index, value in enumerate(shape):
        if value == 1:
            grad = grad.sum(axis=index, keepdims=True)
    assert grad.shape == shape, f"grad shape {grad.shape} != {shape}"
    return grad


class Tensor:
    # Make numpy defer to Tensor: `ndarray * Tensor` calls Tensor.__rmul__
    # instead of numpy building an array of Python objects.
    __array_ufunc__ = None

    def __init__(self, data, _children=(), _op=""):
        self.data = np.array(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._children = _children
        self._op = _op
        self._backward = lambda: None

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tensor(data={self.data}, grad={self.grad})"

    def backward(self):
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        # seed: dL/dL = 1
        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v._backward()

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)

        out_data = self.data + other.data
        out = Tensor(out_data, (self, other), "+")

        def _backward():
            # dC/dA = dC/dB = 1
            self.grad += unbroadcast(out.grad, self.shape)
            other.grad += unbroadcast(out.grad, other.shape)

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)

        out_data = self.data * other.data
        out = Tensor(out_data, (self, other), "*")

        def _backward():
            self.grad += unbroadcast(out.grad * other.data, self.shape)
            other.grad += unbroadcast(out.grad * self.data, other.shape)

        out._backward = _backward
        return out

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "only int/float powers"
        out_data = self.data**k
        out = Tensor(out_data, (self,), f"**{k}")

        def _backward():
            self.grad += out.grad * k * self.data ** (k - 1)

        out._backward = _backward
        return out

    def relu(self):
        out_data = np.maximum(self.data, 0)
        out = Tensor(out_data, (self,), "ReLU")

        def _backward():
            self.grad += out.grad * (out.data > 0)

        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return self * other**-1

    def __rtruediv__(self, other):
        return other * self**-1

    def sum(self, axis=None, keepdims=False):
        out_data = self.data.sum(axis=axis, keepdims=keepdims)
        out = Tensor(out_data, (self,), f"sum(axis={axis}, keepdims={keepdims})")

        def _backward():
            out_grad = out.grad
            if not keepdims and axis is not None:
                out_grad = np.expand_dims(out.grad, axis)
            self.grad += np.broadcast_to(out_grad, self.shape)

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        total = self.sum(axis, keepdims)
        count = self.data.size / total.data.size
        return total / count

    def __matmul__(self, other):
        assert self.data.ndim == 2 and other.data.ndim == 2, "Only 2D matmul supported"
        out = Tensor(self.data @ other.data, (self, other), "@")

        def _backward():
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad

        out._backward = _backward
        return out
