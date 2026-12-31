import math

class Value:

    __slots__ = ("data", "grad", "_prev", "_op", "label", "_backward")

    def __init__(self, data, _children=(), _op="", label=""):
        self.data = data
        self.grad = 0.0
        self._prev = set(_children)
        self._backward = lambda: None
        self._op = _op
        self.label = label

    def __repr__(self):
        tag = f"{self.label}: " if self.label else ""
        return f"Value({tag}data={self.data:.4f}, grad={self.grad:.4f})"

    @staticmethod
    def _wrap(other):
        return other if isinstance(other, Value) else Value(other)

    # Primitive Operations
    def __add__(self, other):
        other = self._wrap(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = self._wrap(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, exponent):
        if not isinstance(exponent, (int, float)):
            raise TypeError("Exponent must be a python int or float.")
        out = Value(self.data ** exponent, (self,), f"**{exponent}")

        def _backward():
            self.grad += (exponent * (self.data**(exponent - 1))) * out.grad

        out._backward = _backward
        return out

    def exp(self):
        val = math.exp(self.data)
        out = Value(val, (self, ), "exp")

        def _backward():
            self.grad += val * out.grad

        out._backward = _backward
        return out

    # Activations
    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self, ), "tanh")

        def _backward():
            self.grad += (1.0 - t*t) * out.grad

        out._backward = _backward
        return out

    def ReLU(self):
        out = Value(self.data if self.data > 0.0 else 0.0, (self, ), "ReLU")

        def _backward():
            self.grad += (1.0 if self.data > 0.0 else 0.0) * out.grad

        out._backward = _backward
        return out
    
    # Derived and reverse operators
    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-self._wrap(other))

    def __truediv__(self, other):
        return self * (self._wrap(other) ** -1)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return self._wrap(other) + (-self)

    def __rtruediv__(self, other):
        return self._wrap(other) * (self ** -1)


    def backward(self):

        topo = []
        visited = set()
        stack = [(self, False)]

        while stack:
            node, processed = stack.pop()

            if processed:
                topo.append(node)
                continue
            if node in visited:
                continue

            visited.add(node)
            stack.append((node, True))
            
            for child in node._prev:
                if child not in visited:
                    stack.append((child, False))

        self.grad = 1.0
        
        for node in reversed(topo):
            node._backward()