from core.GraphSAGE_scratch.layers import GraphSAGELayer
from core.MPNN_scratch.base import GNNModel
from core.utils import GraphUtils


class GraphSAGE(GNNModel):
    """
    GraphSAGE with mean aggregation (full-batch, no neighbour sampling).

    Args:
        in_feat, hid_feat, out_feat: Input, hidden and output (class) sizes.
        layers: Number of hidden-to-hidden layers (0 = 2-layer GraphSAGE).
        dropout: Dropout probability applied to every layer input.
        seed: Seed for weight initialisation and dropout.
    """

    def build_layer(self, in_feat, out_feat):
        return GraphSAGELayer(in_feat, out_feat, rng=self.rng)

    def preprocess(self, A):
        """Row-normalised adjacency D^{-1} A (neighbour mean), computed once per graph."""
        return GraphUtils.mean_norm(A)
