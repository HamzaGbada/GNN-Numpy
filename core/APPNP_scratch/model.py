from core.APPNP_scratch.layers import APPNPPropagation
from core.MLP_scratch.layers import LinearLayer
from core.MPNN_scratch.base import GNNModel
from core.utils import GraphUtils


class APPNP(GNNModel):
    """
    APPNP: "Predict then Propagate" (Klicpera et al., 2019).

        H = MLP(X)                                       (prediction, per node)
        Z = K steps of Z <- (1 - alpha) A_hat Z + alpha H (propagation, no weights)

    Layers: Linear(in, hid) -> (Linear(hid, hid)) x layers -> Linear(hid, out)
    -> APPNPPropagation. ReLU and dropout are used inside the MLP only.

    Args:
        K: Number of propagation steps.
        alpha: Teleport (restart) probability.
        Other arguments: as every GNNModel.
    """

    def __init__(self, in_feat, hid_feat, out_feat, layers=0, K=10, alpha=0.1, **kwargs):
        self.K = K
        self.alpha = alpha
        super().__init__(in_feat, hid_feat, out_feat, layers=layers, **kwargs)

    def build_layer(self, in_feat, out_feat):
        return LinearLayer(in_feat, out_feat, rng=self.rng)

    def build_layers(self, in_feat, hid_feat, out_feat, layers):
        return super().build_layers(in_feat, hid_feat, out_feat, layers) + [
            APPNPPropagation(self.K, self.alpha)
        ]

    def uses_dropout(self, i):
        return i < len(self.layers) - 1      # not on the propagation input

    def uses_activation(self, i):
        return i < len(self.layers) - 2      # no ReLU on the MLP output / propagation

    def preprocess(self, A):
        """A_hat = D_tilde^{-1/2} (A + I) D_tilde^{-1/2}, computed once per graph."""
        return GraphUtils.gcn_norm(A)
