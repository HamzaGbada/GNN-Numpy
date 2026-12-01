"""
Optimizers.

Layers only *compute* gradients (``layer.grads``); an optimizer turns those
gradients into parameter updates. Parameters are updated in place so every
reference to them (layer attributes, BatchNorm, checkpoints) stays valid.

Usage:
    optimizer = Adam(model, lr=0.01, weight_decay=5e-4)
    ...
    model.backward(grad)
    optimizer.step()
"""

import numpy as np


class Optimizer:
    """
    Base class.

    Args:
        model: A ``GNNModel`` (anything with ``parameters()`` yielding
               ``(layer, name)`` pairs).
        lr: Learning rate.
        weight_decay: L2 penalty coefficient. It adds ``weight_decay * p`` to the
            gradient of every parameter listed in its layer's ``decay`` set
            (weights, not biases / BatchNorm / epsilon), i.e. it minimises
            loss + weight_decay / 2 * ||W||^2.
    """

    def __init__(self, model, lr=0.01, weight_decay=0.0):
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay

    def gradient(self, layer, name):
        g = layer.grads[name]
        if self.weight_decay and name in layer.decay:
            g = g + self.weight_decay * layer.params[name]
        return g

    def step(self):
        for i, (layer, name) in enumerate(self.model.parameters()):
            self.update(i, layer.params[name], self.gradient(layer, name))

    def update(self, index, param, grad):
        raise NotImplementedError


class SGD(Optimizer):
    """Plain gradient descent: p <- p - lr * g."""

    def update(self, index, param, grad):
        param -= self.lr * grad


class Adam(Optimizer):
    """
    Adam (Kingma & Ba, 2015) with bias correction:

        m <- b1 m + (1 - b1) g
        v <- b2 v + (1 - b2) g^2
        p <- p - lr * m_hat / (sqrt(v_hat) + eps),
        m_hat = m / (1 - b1^t),  v_hat = v / (1 - b2^t)
    """

    def __init__(self, model, lr=0.01, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(model, lr, weight_decay)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.t = 0
        self.m = {}
        self.v = {}

    def step(self):
        self.t += 1
        super().step()

    def update(self, index, param, grad):
        if index not in self.m:
            self.m[index] = np.zeros_like(param)
            self.v[index] = np.zeros_like(param)
        m, v = self.m[index], self.v[index]
        m *= self.beta1
        m += (1 - self.beta1) * grad
        v *= self.beta2
        v += (1 - self.beta2) * grad**2

        m_hat = m / (1 - self.beta1**self.t)
        v_hat = v / (1 - self.beta2**self.t)
        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
