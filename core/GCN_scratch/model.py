from core.GCN_scratch.layers import GCNLayer
from core.MPNN_scratch.base import GNNModel
from core.utils import GraphUtils


class GCN(GNNModel):
    """
    Graph Convolutional Network.

    Args:
        in_feat, hid_feat, out_feat: Input, hidden and output (class) sizes.
        layers: Number of hidden-to-hidden layers (0 = classic 2-layer GCN).
        dropout: Dropout probability applied to every layer input.
        seed: Seed for weight initialisation and dropout.
    """

    def build_layer(self, in_feat, out_feat):
        return GCNLayer(in_feat, out_feat, rng=self.rng)

    def preprocess(self, A):
        """A_hat = D_tilde^{-1/2} (A + I) D_tilde^{-1/2}, computed once per graph."""
        return GraphUtils.gcn_norm(A)
