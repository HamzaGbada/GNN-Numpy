import numpy as np

from core.MPNN_scratch.base import MPNNLayer


class APPNPPropagation(MPNNLayer):
    """
    Personalized-PageRank propagation of APPNP (Klicpera et al., 2019):

        Z^(0) = H
        Z^(k+1) = (1 - alpha) A_hat Z^(k) + alpha H        k = 0 .. K-1

    - message(): Identity (the predictions H of the MLP)
    - aggregate(): K power-iteration steps; the teleport term alpha * H keeps
      every node anchored to its own prediction, so K can be large without
      oversmoothing
    - update(): Identity

    The layer has no parameters: depth of propagation (K) and depth of the
    neural network are decoupled. ``A`` must be A_hat (see ``APPNP.preprocess``).
    """

    def __init__(self, K=10, alpha=0.1):
        super().__init__()
        if K < 1:
            raise ValueError("K must be >= 1")
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.K = K
        self.alpha = alpha

    def message(self, X, A):
        return X

    def aggregate(self, messages, A):
        Z = messages
        for _ in range(self.K):
            Z = (1 - self.alpha) * (A @ Z) + self.alpha * messages
        return Z

    def update(self, aggregated):
        return aggregated

    def backward(self, grad_out: np.ndarray, input_grad=True):
        """
        Unrolling the K steps backwards, with G = dL/dZ^(K):

            for k = K .. 1:   dL/dH += alpha * G;   G <- (1 - alpha) A_hat^T G
            finally           dL/dH += G            (because Z^(0) = H)
        """
        self.grads = {}
        if not input_grad:
            return None
        G = grad_out
        grad_H = np.zeros_like(grad_out)
        for _ in range(self.K):
            grad_H += self.alpha * G
            G = (1 - self.alpha) * (self.A.T @ G)
        return grad_H + G
