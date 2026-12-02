import numpy as np

from core.MPNN_scratch.base import MPNNLayer
from core.utils import GraphUtils


class LinearLayer(MPNNLayer):
    """
    Fully connected layer, H' = H W + b: an MPNN layer with an empty neighbourhood.

    - message(): Projection, M = H W
    - aggregate(): Nothing to aggregate - every node keeps its own message
    - update(): Bias addition

    It ignores the graph, so a stack of these is a plain MLP: the baseline
    that shows how much a GNN gains from the graph structure.
    """

    def __init__(self, in_feat, out_feat, rng=None):
        super().__init__()
        rng = np.random.default_rng() if rng is None else rng
        self.weight = self.add_param("weight", GraphUtils.glorot(in_feat, out_feat, rng))
        self.bias = self.add_param("bias", np.zeros((1, out_feat)), decay=False)

    def message(self, X, A):
        return X @ self.weight

    def aggregate(self, messages, A):
        return messages

    def update(self, aggregated):
        return aggregated + self.bias

    def backward(self, grad_out: np.ndarray, input_grad=True):
        """dL/dW = X^T G, dL/db = sum_i G_i, dL/dX = G W^T."""
        self.grads = {
            "weight": self.X.T @ grad_out,
            "bias": np.sum(grad_out, axis=0, keepdims=True),
        }
        if not input_grad:
            return None
        return grad_out @ self.weight.T
