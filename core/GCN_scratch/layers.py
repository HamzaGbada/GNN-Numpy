import numpy as np

from core.MPNN_scratch.base import MPNNLayer
from core.utils import GraphUtils


class GCNLayer(MPNNLayer):
    """
    Graph Convolutional Network layer (Kipf & Welling, 2017):

        H' = A_hat (H W) + b,   A_hat = D_tilde^{-1/2} (A + I) D_tilde^{-1/2}

    Implements GCN as a specialization of MPNN:
    - message(): Linear projection of every node, M = H W
    - aggregate(): Propagation with the normalised adjacency, A_hat @ M
    - update(): Bias addition (the activation is applied by the model)

    Projecting before propagating computes A_hat (H W) instead of (A_hat H) W:
    the same result by associativity, but O(N F_out) wide instead of O(N F_in),
    which is much cheaper when F_in >> F_out (e.g. 1433 -> 16 on Cora).

    The layer expects ``A`` to already be A_hat (see ``GCN.preprocess``).
    """

    def __init__(self, in_feat, out_feat, rng=None):
        super().__init__()
        rng = np.random.default_rng() if rng is None else rng
        self.weight = self.add_param("weight", GraphUtils.glorot(in_feat, out_feat, rng))
        self.bias = self.add_param("bias", np.zeros((1, out_feat)), decay=False)

    def message(self, X, A):
        """Project node features: M = X W."""
        return X @ self.weight

    def aggregate(self, messages, A):
        """Weighted sum over neighbours (and self) with A_hat."""
        return A @ messages

    def update(self, aggregated):
        """Add the bias."""
        return aggregated + self.bias

    def backward(self, grad_out: np.ndarray, input_grad=True):
        """
        With Z = A_hat X W + b and G = dL/dZ:

            dL/db = sum_i G_i
            dL/dM = A_hat^T G           (M = X W)
            dL/dW = X^T (A_hat^T G)
            dL/dX = (A_hat^T G) W^T
        """
        grad_messages = self.A.T @ grad_out
        self.grads = {
            "weight": self.X.T @ grad_messages,
            "bias": np.sum(grad_out, axis=0, keepdims=True),
        }
        if not input_grad:
            return None
        return grad_messages @ self.weight.T
