import numpy as np


def is_sparse(A) -> bool:
    """True for scipy.sparse matrices (checked without importing scipy)."""
    return hasattr(A, "tocsr")


class GraphUtils:
    """Stateless helpers: activations, graph operators, losses and metrics."""

    # ------------------------------------------------------------------
    # Activations
    # ------------------------------------------------------------------
    @staticmethod
    def ReLU(x: np.ndarray) -> np.ndarray:
        return x * (x > 0)

    @staticmethod
    def leaky_relu(x: np.ndarray, alpha=0.2) -> np.ndarray:
        return np.where(x > 0, x, alpha * x)

    @staticmethod
    def leaky_relu_backward(x: np.ndarray, alpha=0.2):
        """Derivative of LeakyReLU with respect to its input x."""
        return np.where(x > 0, 1.0, alpha)

    @staticmethod
    def softmax(x: np.ndarray) -> np.ndarray:
        """Numerically stable row-wise softmax."""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    # ------------------------------------------------------------------
    # Graph operators (all computed once per graph, never per layer)
    #
    # Each accepts a dense ndarray or a scipy.sparse matrix and returns the
    # same kind. Layers only use ``P @ H`` and ``P.T @ G``, which work for
    # both, so every model runs on sparse graphs without code changes.
    # ------------------------------------------------------------------
    @staticmethod
    def scale_rows_cols(A, row_scale, col_scale):
        """diag(row_scale) @ A @ diag(col_scale) by broadcasting (no N x N diagonal matrices)."""
        if is_sparse(A):
            return A.tocsr().multiply(row_scale[:, None]).multiply(col_scale[None, :]).tocsr()
        return row_scale[:, None] * A * col_scale[None, :]

    @staticmethod
    def add_self_loops(A):
        """
        Return A with a weight-1 self-loop on every node that has none.

        Existing self-loops are kept as they are, so calling this twice is safe.
        """
        if is_sparse(A):
            A = A.tocsr().astype(float)  # astype copies
            diag = A.diagonal()
            diag[diag == 0] = 1.0
            A.setdiag(diag)
            return A
        A = np.array(A, dtype=float, copy=True)
        diag = np.diagonal(A).copy()
        diag[diag == 0] = 1.0
        np.fill_diagonal(A, diag)
        return A

    @staticmethod
    def remove_self_loops(A):
        """Return A with its diagonal set to zero."""
        if is_sparse(A):
            A = A.tocsr().astype(float)
            A.setdiag(0.0)
            A.eliminate_zeros()
            return A
        A = np.array(A, dtype=float, copy=True)
        np.fill_diagonal(A, 0.0)
        return A

    @staticmethod
    def degree(A) -> np.ndarray:
        """Weighted out-degree vector d_i = sum_j A_ij, shape (N,)."""
        return np.asarray(A.sum(axis=1)).ravel()

    @staticmethod
    def gcn_norm(A):
        """
        Kipf & Welling renormalised adjacency (the GCN propagation operator):

            A_hat = D_tilde^{-1/2} (A + I) D_tilde^{-1/2},  D_tilde_ii = sum_j (A + I)_ij

        This is a low-pass filter with spectrum in (-1, 1]. Diagonal scaling is
        done by broadcasting a degree *vector*: no N x N inverse is ever formed.
        """
        A_tilde = GraphUtils.add_self_loops(A)
        deg = GraphUtils.degree(A_tilde)
        d_inv_sqrt = 1.0 / np.sqrt(deg)
        return GraphUtils.scale_rows_cols(A_tilde, d_inv_sqrt, d_inv_sqrt)

    @staticmethod
    def mean_norm(A):
        """
        Row-normalised adjacency D^{-1} A (mean over neighbours).

        Rows of isolated nodes stay all-zero (their neighbour mean is 0).
        """
        if not is_sparse(A):
            A = np.asarray(A, dtype=float)
        deg = GraphUtils.degree(A).astype(float)
        d_inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
        return GraphUtils.scale_rows_cols(A, d_inv, np.ones_like(d_inv))

    @staticmethod
    def drop_edges(A, p, rng):
        """
        DropEdge: remove every undirected edge independently with probability p.

        ``A`` must be symmetric; an edge (i, j) and its reverse (j, i) are
        dropped together, so the result stays symmetric. Self-loops are kept.
        """
        if is_sparse(A):
            import scipy.sparse as sp

            upper = sp.triu(A, k=1, format="coo")
            keep = rng.random(upper.nnz) >= p
            upper = sp.coo_matrix(
                (upper.data[keep], (upper.row[keep], upper.col[keep])), shape=A.shape
            )
            return (upper + upper.T + sp.diags(A.diagonal())).tocsr()
        keep = np.triu(rng.random(A.shape) >= p, k=1)
        keep = keep | keep.T
        np.fill_diagonal(keep, True)
        return A * keep

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    @staticmethod
    def glorot(in_feat: int, out_feat: int, rng: np.random.Generator) -> np.ndarray:
        """Glorot / Xavier uniform: U(-s, s), s = sqrt(6 / (fan_in + fan_out))."""
        limit = np.sqrt(6.0 / (in_feat + out_feat))
        return rng.uniform(-limit, limit, size=(in_feat, out_feat))

    # ------------------------------------------------------------------
    # Loss & metrics
    # ------------------------------------------------------------------
    @staticmethod
    def softmax_cross_entropy(logits: np.ndarray, y: np.ndarray, mask=None):
        """
        Fused softmax + categorical cross-entropy on raw logits.

        Args:
            logits: Unnormalised scores, shape (N, C).
            y: One-hot labels, shape (N, C).
            mask: Optional boolean mask (N,) selecting the nodes that count
                  (e.g. the training nodes). Defaults to all nodes.

        Returns:
            (loss, grad) where loss is the mean CE over the selected nodes and
            grad = dLoss/dlogits, which is (softmax - y) / n on selected rows
            and 0 elsewhere.
        """
        if mask is None:
            mask = np.ones(logits.shape[0], dtype=bool)
        n = int(np.sum(mask))

        shifted = logits - np.max(logits, axis=1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))

        loss = -np.sum(y[mask] * log_probs[mask]) / n

        grad = np.zeros_like(logits)
        grad[mask] = (np.exp(log_probs[mask]) - y[mask]) / n
        return loss, grad

    @staticmethod
    def accuracy(logits: np.ndarray, y: np.ndarray, mask=None) -> float:
        """Fraction of nodes (optionally masked) whose argmax matches the label."""
        if mask is None:
            mask = np.ones(logits.shape[0], dtype=bool)
        pred = np.argmax(logits[mask], axis=1)
        true = np.argmax(y[mask], axis=1)
        return float(np.mean(pred == true))


class BatchNorm1D:
    """
    Batch normalisation over the node dimension.

    Like the GNN layers, ``backward`` only *computes* gradients (stored in
    ``self.grads``); parameters are updated by an optimizer.
    """

    def __init__(self, dim, eps=1e-5, momentum=0.9):
        self.eps = eps
        self.momentum = momentum

        # learnable parameters
        self.gamma = np.ones((1, dim))
        self.beta = np.zeros((1, dim))
        self.grads = {}

        # running statistics, used in evaluation mode (updated in place)
        self.running_mean = np.zeros((1, dim))
        self.running_var = np.ones((1, dim))

        # cache
        self.X_hat = None
        self.inv_std = None

    def forward(self, X, training=True):
        """X: (N, F)"""
        if training:
            mean = X.mean(axis=0, keepdims=True)
            var = X.var(axis=0, keepdims=True)

            self.running_mean *= self.momentum
            self.running_mean += (1 - self.momentum) * mean
            self.running_var *= self.momentum
            self.running_var += (1 - self.momentum) * var
        else:
            mean = self.running_mean
            var = self.running_var

        self.inv_std = 1.0 / np.sqrt(var + self.eps)
        self.X_hat = (X - mean) * self.inv_std
        return self.gamma * self.X_hat + self.beta

    def backward(self, grad_out):
        """
        Gradient of a training-mode forward pass.

        Using X_hat = (X - mu) / sigma, the standard closed form is
            dX = (1/N) * inv_std * (N*dX_hat - sum(dX_hat) - X_hat * sum(dX_hat * X_hat))
        """
        N = grad_out.shape[0]
        self.grads = {
            "gamma": np.sum(grad_out * self.X_hat, axis=0, keepdims=True),
            "beta": np.sum(grad_out, axis=0, keepdims=True),
        }

        dX_hat = grad_out * self.gamma
        return (self.inv_std / N) * (
            N * dX_hat
            - np.sum(dX_hat, axis=0, keepdims=True)
            - self.X_hat * np.sum(dX_hat * self.X_hat, axis=0, keepdims=True)
        )


class PairNorm:
    """
    PairNorm (Zhao & Akoglu, 2020), a parameter-free normalisation against
    oversmoothing. It keeps the total pairwise distance between node
    embeddings constant:

        C = X - mean_i(X_i)                       (centre)
        Y = s * C / sqrt(mean_i ||C_i||^2)        (rescale)
    """

    def __init__(self, scale=1.0, eps=1e-6):
        self.scale = scale
        self.eps = eps
        self.C = None
        self.r = None

    def forward(self, X):
        self.C = X - X.mean(axis=0, keepdims=True)
        self.r = np.sqrt(np.mean(np.sum(self.C**2, axis=1)) + self.eps)
        return self.scale * self.C / self.r

    def backward(self, grad_out):
        """
        With r^2 = (1/N) sum_i ||C_i||^2 (so dr/dC = C / (N r)) and G = dL/dY:

            dL/dC = (s / r) * (G - C * sum(G * C) / (N r^2))
            dL/dX = dL/dC - mean_i(dL/dC_i)           (centring)
        """
        N = grad_out.shape[0]
        C, r = self.C, self.r
        grad_C = (self.scale / r) * (grad_out - C * np.sum(grad_out * C) / (N * r**2))
        return grad_C - grad_C.mean(axis=0, keepdims=True)
