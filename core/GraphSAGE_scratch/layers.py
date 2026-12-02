import numpy as np

from core.MPNN_scratch.base import MPNNLayer
from core.utils import GraphUtils


class GraphSAGELayer(MPNNLayer):
    """
    GraphSAGE layer with the mean aggregator (Hamilton et al., 2017):

        H' = H W_self + (D^{-1} A H) W_neigh + b

    Implements GraphSAGE as a specialization of MPNN:
    - message(): Neighbour messages, M = H W_neigh
    - aggregate(): Mean over neighbours, D^{-1} A @ M
    - update(): Combine with the node's own state, H W_self + aggregated + b
      (the activation is applied by the model)

    Because the mean is linear, (D^{-1} A H) W_neigh = D^{-1} A (H W_neigh):
    projecting first keeps the aggregation narrow (F_out instead of F_in).

    The layer expects ``A`` to already be D^{-1} A (see ``GraphSAGE.preprocess``).
    """

    def __init__(self, in_feat, out_feat, rng=None):
        super().__init__()
        rng = np.random.default_rng() if rng is None else rng
        # Separate weights (canonical GraphSAGE)
        self.W_self = self.add_param("W_self", GraphUtils.glorot(in_feat, out_feat, rng))
        self.W_neigh = self.add_param("W_neigh", GraphUtils.glorot(in_feat, out_feat, rng))
        self.bias = self.add_param("bias", np.zeros((1, out_feat)), decay=False)

    def message(self, X, A):
        """Project neighbour features: M = X W_neigh."""
        return X @ self.W_neigh

    def aggregate(self, messages, A):
        """Mean aggregation over neighbours: (D^{-1} A) @ M."""
        return A @ messages

    def update(self, aggregated):
        """Self term + neighbour mean + bias."""
        return self.X @ self.W_self + aggregated + self.bias

    def backward(self, grad_out: np.ndarray, input_grad=True):
        """
        With G = dL/dH' and P = D^{-1} A:

            dL/dW_self  = X^T G
            dL/dW_neigh = X^T (P^T G)
            dL/db       = sum_i G_i
            dL/dX       = G W_self^T + (P^T G) W_neigh^T
        """
        grad_messages = self.A.T @ grad_out
        self.grads = {
            "W_self": self.X.T @ grad_out,
            "W_neigh": self.X.T @ grad_messages,
            "bias": np.sum(grad_out, axis=0, keepdims=True),
        }
        if not input_grad:
            return None
        return grad_out @ self.W_self.T + grad_messages @ self.W_neigh.T
