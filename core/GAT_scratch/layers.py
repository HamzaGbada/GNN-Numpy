import numpy as np

from core.MPNN_scratch.base import MPNNLayer
from core.utils import GraphUtils


class GATLayer(MPNNLayer):
    """
    Multi-head Graph Attention Network layer (Velickovic et al., 2018).

    For every head h = 1..K, with Z^h = H W^h:

        e^h_ij     = LeakyReLU(a^h_l . z^h_i + a^h_r . z^h_j)    for every edge j -> i
        alpha^h_ij = softmax_j(e^h_ij)                           over the neighbours of i
        out^h_i    = sum_j alpha^h_ij z^h_j

    and the heads are concatenated, H'_i = [out^1_i || ... || out^K_i] + b
    (hidden layers), or averaged, H'_i = mean_h out^h_i + b (output layer).

    Implements GAT as a specialization of MPNN, with one message per *edge*:
    - message(): Project nodes (Z = H W) and score every edge,
      e_k = LeakyReLU(s_l[i_k] + s_r[j_k])
    - aggregate(): Softmax of the scores over each node's incoming edges
      (optionally with attention dropout), then the attention-weighted sum of
      neighbour features, per head
    - update(): Concatenate or average the heads, add the bias (the
      activation is applied by the model)

    Splitting a = [a_l || a_r] makes a . [z_i || z_j] = (Z a_l)_i + (Z a_r)_j, so
    two matrix products score all edges at once: no Python loop and O(E F)
    work instead of O(N^2 F).

    Args:
        in_feat, out_feat: Input size and output size *per head*.
        heads: Number of attention heads K.
        concat: Concatenate the heads (output K * out_feat) or average them.
        alpha: LeakyReLU negative slope.
        attn_dropout: Dropout probability on the attention coefficients
            (training mode only; each node then sees a random neighbourhood).

    The layer expects ``A`` to be an ``EdgeIndex`` of the graph *with
    self-loops* (see ``GAT.preprocess``), so every node also attends to itself.
    """

    def __init__(self, in_feat, out_feat, heads=1, concat=True, alpha=0.2, attn_dropout=0.0, rng=None):
        super().__init__()
        self.rng = np.random.default_rng() if rng is None else rng
        self.heads, self.F_out, self.concat = heads, out_feat, concat
        self.alpha = alpha  # LeakyReLU slope
        self.attn_dropout = attn_dropout

        # All heads' projections side by side: W = [W^1 | ... | W^K]
        self.W = self.add_param("W", GraphUtils.glorot(in_feat, heads * out_feat, self.rng))
        # Column h of a is [a^h_l ; a^h_r]
        self.a = self.add_param("a", GraphUtils.glorot(2 * out_feat, heads, self.rng))
        width = heads * out_feat if concat else out_feat
        self.bias = self.add_param("bias", np.zeros((1, width)), decay=False)

        # Cache for backward
        self.Z = None          # projected features (N, K, F_out)
        self.scores = None     # pre-activation edge scores s_l[i] + s_r[j], (E, K)
        self.attention = None  # softmax output per edge and head, (E, K)
        self.attn_used = None  # attention after dropout, (E, K)
        self.attn_mask = None  # attention dropout mask, (E, K) or None

    @property
    def a_l(self):
        return self.a[: self.F_out]   # (F_out, K)

    @property
    def a_r(self):
        return self.a[self.F_out :]   # (F_out, K)

    def message(self, X, A):
        """Project nodes and compute one attention logit per edge (i <- j) and head."""
        N = X.shape[0]
        Z = (X @ self.W).reshape(N, self.heads, self.F_out)
        s_l = np.einsum("nhf,fh->nh", Z, self.a_l)   # receiving node i
        s_r = np.einsum("nhf,fh->nh", Z, self.a_r)   # sending node j
        self.Z = Z
        self.scores = s_l[A.dst] + s_r[A.src]
        e = GraphUtils.leaky_relu(self.scores, self.alpha)
        return Z, e

    def aggregate(self, messages, A):
        """Softmax over each node's incoming edges, then alpha-weighted sum of z_j, per head."""
        Z, e = messages
        self.attention = A.segment_softmax(e)

        self.attn_mask = None
        self.attn_used = self.attention
        if self.training and self.attn_dropout > 0:
            keep = 1.0 - self.attn_dropout
            self.attn_mask = self.rng.random(self.attention.shape) < keep
            self.attn_used = self.attention * self.attn_mask * (1.0 / keep)

        return A.segment_sum(self.attn_used[:, :, None] * Z[A.src])  # (N, K, F_out)

    def update(self, aggregated):
        """Concatenate (or average) the heads and add the bias."""
        N = aggregated.shape[0]
        if self.concat:
            return aggregated.reshape(N, self.heads * self.F_out) + self.bias
        return aggregated.mean(axis=1) + self.bias

    def backward(self, dOut: np.ndarray, input_grad=True):
        """
        Reverse of the forward pass, edge-wise (edge k: j -> i), for every head:

            out_i = sum_k alpha_k z_j
            d alpha_k = dOut_i . z_j                    dZ_j += alpha_k dOut_i
            d e_k     = alpha_k (d alpha_k - sum_{k' -> i} alpha_k' d alpha_k')   (softmax)
            d s_k     = d e_k * LeakyReLU'(s_l[i] + s_r[j])
            d s_l[i]  = sum_{k -> i} d s_k,             d s_r[j] = sum_{k from j} d s_k
            d a_l = Z^T d s_l,  d a_r = Z^T d s_r,      dZ += d s_l a_l^T + d s_r a_r^T
            dW = X^T dZ,        dX = dZ W^T
        """
        A, Z = self.A, self.Z
        N = Z.shape[0]

        # ---- 0. Heads: concatenation / mean backward ----
        if self.concat:
            d_agg = dOut.reshape(N, self.heads, self.F_out)
        else:
            d_agg = np.repeat(dOut[:, None, :] / self.heads, self.heads, axis=1)

        # ---- 1. Aggregation backward ----
        d_dst = d_agg[A.dst]                                          # (E, K, F)
        d_used = np.sum(d_dst * Z[A.src], axis=2)                     # (E, K)
        dZ = A.scatter_src(self.attn_used[:, :, None] * d_dst)        # (N, K, F)

        # ---- 2. Attention dropout + softmax backward (per destination node) ----
        d_alpha = d_used
        if self.attn_mask is not None:
            d_alpha = d_used * self.attn_mask * (1.0 / (1.0 - self.attn_dropout))
        alpha = self.attention
        weighted = A.segment_sum(alpha * d_alpha)                     # (N, K)
        d_e = alpha * (d_alpha - weighted[A.dst])

        # ---- 3. LeakyReLU + attention scores backward ----
        d_s = d_e * GraphUtils.leaky_relu_backward(self.scores, self.alpha)
        d_s_l = A.segment_sum(d_s)                                    # (N, K)
        d_s_r = A.scatter_src(d_s)                                    # (N, K)
        da = np.concatenate(
            [np.einsum("nhf,nh->fh", Z, d_s_l), np.einsum("nhf,nh->fh", Z, d_s_r)]
        )
        dZ += d_s_l[:, :, None] * self.a_l.T[None] + d_s_r[:, :, None] * self.a_r.T[None]

        # ---- 4. Linear backward ----
        dZ = dZ.reshape(N, self.heads * self.F_out)
        self.grads = {"W": self.X.T @ dZ, "a": da, "bias": np.sum(dOut, axis=0, keepdims=True)}
        if not input_grad:
            return None
        return dZ @ self.W.T
