import numpy as np

from core.MPNN_scratch.base import MPNNLayer
from core.utils import GraphUtils, BatchNorm1D


class GINLayer(MPNNLayer):
    """
    Graph Isomorphism Network layer (Xu et al., 2019):

        H' = MLP( (1 + eps) H + A H ),   MLP(S) = ReLU(BN(S W1 + b1)) W2 + b2

    Implements GIN as a specialization of MPNN:
    - message(): Identity (pass through features)
    - aggregate(): Sum aggregation A @ H
    - update(): (1 + eps) H + aggregated, then the 2-layer MLP with BatchNorm
      (the activation after the MLP is applied by the model)

    The layer expects ``A`` to be the raw adjacency without self-loops: the
    node's own contribution is weighted separately by (1 + eps).
    """

    def __init__(self, in_feat, out_feat, eps=0.0, learn_eps=True, rng=None):
        super().__init__()
        rng = np.random.default_rng() if rng is None else rng
        # MLP parameters (1 hidden layer MLP)
        self.W1 = self.add_param("W1", GraphUtils.glorot(in_feat, out_feat, rng))
        self.b1 = self.add_param("b1", np.zeros((1, out_feat)), decay=False)
        self.W2 = self.add_param("W2", GraphUtils.glorot(out_feat, out_feat, rng))
        self.b2 = self.add_param("b2", np.zeros((1, out_feat)), decay=False)

        # BatchNorm: its gamma/beta are registered as this layer's params and its
        # running statistics as buffers (same arrays, so updates stay in sync).
        self.bn = BatchNorm1D(out_feat)
        self.add_param("gamma", self.bn.gamma, decay=False)
        self.add_param("beta", self.bn.beta, decay=False)
        self.buffers = {"running_mean": self.bn.running_mean, "running_var": self.bn.running_var}

        # epsilon, stored as a 1-element array so it can be updated in place
        self.learn_eps = learn_eps
        self.eps = np.array([float(eps)])
        if learn_eps:
            self.add_param("eps", self.eps, decay=False)

        # Additional caches for backward
        self.S = None
        self.A1 = None

    def message(self, H, A):
        """Identity message - features passed through unchanged."""
        return H

    def aggregate(self, messages, A):
        """Sum aggregation: A @ H."""
        return A @ messages

    def update(self, aggregated):
        """GIN update: S = (1 + eps) H + A H, then MLP(S)."""
        self.S = (1 + self.eps) * self.X + aggregated

        Z1 = self.S @ self.W1 + self.b1
        self.A1 = GraphUtils.ReLU(self.bn.forward(Z1, training=self.training))
        return self.A1 @ self.W2 + self.b2

    def backward(self, grad_out: np.ndarray, input_grad=True):
        """
        Reverse of update() then aggregate(). Every gradient is computed from
        the *current* parameters; nothing is modified here, so the order of
        the computations below does not matter.

            dL/dS   = (dL/dZ1) W1^T
            dL/deps = sum(dL/dS * H)
            dL/dH   = (1 + eps) dL/dS + A^T dL/dS
        """
        # ---- MLP backward ----
        grad_A1 = grad_out @ self.W2.T
        grad_Z1_bn = grad_A1 * (self.A1 > 0)
        grad_Z1 = self.bn.backward(grad_Z1_bn)
        grad_S = grad_Z1 @ self.W1.T

        self.grads = {
            "W1": self.S.T @ grad_Z1,
            "b1": np.sum(grad_Z1, axis=0, keepdims=True),
            "W2": self.A1.T @ grad_out,
            "b2": np.sum(grad_out, axis=0, keepdims=True),
            "gamma": self.bn.grads["gamma"],
            "beta": self.bn.grads["beta"],
        }
        if self.learn_eps:
            self.grads["eps"] = np.array([np.sum(grad_S * self.X)])

        # ---- gradient w.r.t input H (self term + sum aggregation) ----
        if not input_grad:
            return None
        return (1 + self.eps) * grad_S + self.A.T @ grad_S
