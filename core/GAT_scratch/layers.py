import numpy as np

from core.MPNN_scratch.base import MPNNLayer
from core.utils import GraphUtils


class GATLayer(MPNNLayer):
    """
    Graph Attention Network layer (single head, Velickovic et al., 2018):

        Z = H W
        e_ij = LeakyReLU(a_l . z_i + a_r . z_j)          for every edge j -> i
        alpha_ij = softmax_j(e_ij)                        over the neighbours of i
        H'_i = sum_j alpha_ij z_j + b

    Implements GAT as a specialization of MPNN:
    - message(): Compute attention scores via learned attention mechanism
    - aggregate(): Apply masked softmax and attention-weighted aggregation
    - update(): Apply bias addition (the activation is applied by the model)

    The layer expects ``A`` to be the adjacency mask *with self-loops* (see
    ``GAT.preprocess``), so every node also attends to itself.
    """

    def __init__(self, in_feat, out_feat, alpha=0.2, rng=None):
        super().__init__()
        rng = np.random.default_rng() if rng is None else rng
        self.W = self.add_param("W", GraphUtils.glorot(in_feat, out_feat, rng))

        # Attention vector a = [a_l || a_r]
        self.a = self.add_param("a", GraphUtils.glorot(2 * out_feat, 1, rng))

        self.bias = self.add_param("bias", np.zeros((1, out_feat)), decay=False)
        self.alpha = alpha  # LeakyReLU slope

        # Cache for backward
        self.H = None
        self.e = None
        self.attention = None

    def message(self, X, A):
        """
        Compute linear projection and attention logits.

        Returns the projected features H and computes attention scores e.
        """
        # Linear projection
        H = X @ self.W
        self.H = H
        N, F_out = H.shape

        # Attention logits (only defined on edges; masked out elsewhere)
        e = np.zeros((N, N))

        for i in range(N):
            for j in range(N):
                if A[i, j] != 0:
                    concat = np.concatenate([H[i], H[j]])
                    score = (concat @ self.a)[0]
                    e[i, j] = GraphUtils.leaky_relu(score, self.alpha)

        self.e = e

        # Return both H and e as a tuple for aggregate step
        return (H, e)

    def aggregate(self, messages, A):
        """
        Apply masked softmax and compute attention-weighted aggregation.
        """
        H, e = messages

        # Masked softmax
        attention = GraphUtils.masked_softmax(e, A)
        self.attention = attention

        # Attention-weighted aggregation
        return attention @ H

    def update(self, aggregated):
        """Apply bias addition."""
        return aggregated + self.bias

    def backward(self, dOut: np.ndarray):
        """
        Backward pass for GAT layer.

        Args:
            dOut: Gradient of loss with respect to output (N, F_out)

        Returns:
            Gradient with respect to input features
        """
        X, H, A, alpha = self.X, self.H, self.A, self.attention
        N, F_out = H.shape

        dH = np.zeros_like(H)
        da = np.zeros_like(self.a)
        dbias = np.sum(dOut, axis=0, keepdims=True)

        # ---- 1. Aggregation backward ----
        dAlpha = dOut @ H.T  # (N, N)
        dH += alpha.T @ dOut

        # ---- 2. Softmax backward ----
        # dE_ij = alpha_ij * (dAlpha_ij - sum_k alpha_ik dAlpha_ik)
        dE = np.zeros_like(alpha)

        for i in range(N):
            for j in range(N):
                if A[i, j] != 0:
                    for k in range(N):
                        if A[i, k] != 0:
                            if j == k:
                                dE[i, j] += (
                                    alpha[i, j] * (1 - alpha[i, j]) * dAlpha[i, j]
                                )
                            else:
                                dE[i, j] -= alpha[i, j] * alpha[i, k] * dAlpha[i, k]

        # ---- 3. Attention backward (a and H) ----
        for i in range(N):
            for j in range(N):
                if A[i, j] != 0:
                    concat = np.concatenate([H[i], H[j]]).reshape(-1, 1)  # (2F, 1)

                    z = (concat.T @ self.a)[0, 0]  # scalar
                    grad = GraphUtils.leaky_relu_backward(z, self.alpha) * dE[i, j]

                    # Gradient w.r.t attention vector a
                    da += grad * concat  # (2F,1)

                    # Gradient w.r.t node embeddings
                    dH[i] += (grad * self.a[:F_out]).flatten()
                    dH[j] += (grad * self.a[F_out:]).flatten()

        # ---- 4. Linear backward ----
        self.grads = {"W": X.T @ dH, "a": da, "bias": dbias}
        return dH @ self.W.T
