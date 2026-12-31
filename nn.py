import math
import random
from engine import Value

class Module:

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self):
        return []

class Neuron(Module):

    def __init__(self, nin, activation="ReLU", rng=None):
        gen = rng if rng is not None else random
        scale = math.sqrt(2.0 / nin) if activation == "ReLU" else math.sqrt(1.0 / nin)

        self.w = [Value(gen.gauss(0.0, scale)) for _ in range(nin)]
        self.b = Value(0.0)
        self.activation = activation

    def __call__(self, x):
        total = self.b

        for w_i, x_i in zip(self.w, x):
            total = total + w_i*x_i

        if self.activation == "ReLU":
            return total.ReLU()
        if self.activation == "tanh":
            return total.tanh()
        return total

    def parameters(self):
        return self.w + [self.b]

    def __repr__(self):
        act = self.activation if self.activation else "linear"
        return f"Neuron(in={len(self.w)}, act={act})"


class Layer(Module):
    def __init__(self, n_in, n_out, activation="ReLU", rng=None):
        self.neurons = [
            Neuron(n_in, activation, rng=rng) for _ in range(n_out)
        ]

    def __call__(self, x):
        outs = [neuron(x) for neuron in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]

    def __repr__(self):
        return f"Layer({len(self.neurons)} neurons)"


class MLP(Module):
    def __init__(self, n_in, layer_sizes, hidden_activation="ReLU", seed=42):
        rng = random.Random(seed)
        dims = [n_in] + list(layer_sizes)
        self.layers = []
        for i in range(len(layer_sizes)):
            is_last = i == len(layer_sizes) - 1
            act = None if is_last else hidden_activation
            self.layers.append(Layer(dims[i], dims[i + 1], activation=act, rng=rng))

    def __call__(self, x):
        out = x
        for layer in self.layers:
            out = layer(out)
        return out

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        dims = [len(self.layers[0].neurons[0].w)] + [len(layer.neurons) for layer in self.layers]
        return f"MLP(arch={' -> '.join(map(str, dims))}, params={len(self.parameters())})"