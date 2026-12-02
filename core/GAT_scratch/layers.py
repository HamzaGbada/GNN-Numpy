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

    Implements GAT as a specialization of MPNN, with one message per *edge*:
    - message(): Project nodes (Z = H W) and score every edge, e_k = LeakyReLU(s_l[i_k] + s_r[j_k])
    - aggregate(): Softmax of the scores over each node's incoming edges, then
      the attention-weighted sum of neighbour features
    - update(): Bias addition (the activation is applied by the model)

    Splitting a = [a_l || a_r] makes a . [z_i || z_j] = (Z a_l)_i + (Z a_r)_j, so
    two matrix-vector products score all edges at once: no Python loop and
    O(E F) work instead of O(N^2 F).

    The layer expects ``A`` to be an ``EdgeIndex`` of the graph *with self-loops*
    (see ``GAT.preprocess``), so every node also attends to itself.
    """

    def __init__(self, in_feat, out_feat, alpha=0.2, rng=None):
        super().__init__()
        rng = np.random.default_rng() if rng is None else rng
        self.F_out = out_feat
        self.W = self.add_param("W", GraphUtils.glorot(in_feat, out_feat, rng))

        # Attention vector a = [a_l || a_r]
        self.a = self.add_param("a", GraphUtils.glorot(2 * out_feat, 1, rng))

        self.bias = self.add_param("bias", np.zeros((1, out_feat)), decay=False)
        self.alpha = alpha  # LeakyReLU slope

        # Cache for backward
        self.Z = None          # projected features (N, F_out)
        self.scores = None     # pre-activation edge scores s_l[i] + s_r[j], (E,)
        self.attention = None  # alpha per edge, (E,)

    @property
    def a_l(self):
        return self.a[: self.F_out, 0]

    @property
    def a_r(self):
        return self.a[self.F_out :, 0]

    def message(self, X, A):
        """Project nodes and compute one attention logit per edge (i <- j)."""
        Z = X @ self.W
        s_l = Z @ self.a_l          # (N,) contribution of the receiving node i
        s_r = Z @ self.a_r          # (N,) contribution of the sending node j
        self.Z = Z
        self.scores = s_l[A.dst] + s_r[A.src]
        e = GraphUtils.leaky_relu(self.scores, self.alpha)
        return Z, e

    def aggregate(self, messages, A):
        """Softmax over each node's incoming edges, then alpha-weighted sum of z_j."""
        Z, e = messages
        self.attention = A.segment_softmax(e)
        return A.segment_sum(self.attention[:, None] * Z[A.src])

    def update(self, aggregated):
        """Apply bias addition."""
        return aggregated + self.bias

    def backward(self, dOut: np.ndarray, input_grad=True):
        """
        Reverse of the forward pass, edge-wise (k is an edge j -> i):

            out_i = sum_k alpha_k z_j + b
            d alpha_k = dOut_i . z_j                    dZ_j += alpha_k dOut_i
            d e_k     = alpha_k (d alpha_k - sum_{k' -> i} alpha_k' d alpha_k')   (softmax)
            d s_k     = d e_k * LeakyReLU'(s_l[i] + s_r[j])
            d s_l[i]  = sum_{k -> i} d s_k,             d s_r[j] = sum_{k from j} d s_k
            d a_l = Z^T d s_l,  d a_r = Z^T d s_r,      dZ += d s_l a_l^T + d s_r a_r^T
            dW = X^T dZ,        dX = dZ W^T
        """
        A, Z, alpha = self.A, self.Z, self.attention
        N = Z.shape[0]

        # ---- 1. Aggregation backward ----
        dOut_dst = dOut[A.dst]                                   # (E, F)
        d_alpha = np.sum(dOut_dst * Z[A.src], axis=1)            # (E,)
        dZ = np.zeros_like(Z)
        np.add.at(dZ, A.src, alpha[:, None] * dOut_dst)

        # ---- 2. Softmax backward (per destination node) ----
        weighted = A.segment_sum(alpha * d_alpha)                # (N,)
        d_e = alpha * (d_alpha - weighted[A.dst])

        # ---- 3. LeakyReLU + attention scores backward ----
        d_s = d_e * GraphUtils.leaky_relu_backward(self.scores, self.alpha)
        d_s_l = np.bincount(A.dst, weights=d_s, minlength=N)
        d_s_r = np.bincount(A.src, weights=d_s, minlength=N)
        da = np.concatenate([Z.T @ d_s_l, Z.T @ d_s_r])[:, None]
        dZ += np.outer(d_s_l, self.a_l) + np.outer(d_s_r, self.a_r)

        # ---- 4. Linear backward ----
        self.grads = {"W": self.X.T @ dZ, "a": da, "bias": np.sum(dOut, axis=0, keepdims=True)}
        if not input_grad:
            return None
        return dZ @ self.W.T
