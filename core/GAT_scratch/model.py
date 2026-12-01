from core.GAT_scratch.layers import GATLayer
from core.MPNN_scratch.base import GNNModel
from core.utils import GraphUtils


class GAT(GNNModel):
    """
    Graph Attention Network (single attention head per layer).

    Args:
        in_feat, hid_feat, out_feat: Input, hidden and output (class) sizes.
        layers: Number of hidden-to-hidden layers (0 = 2-layer GAT).
        dropout: Dropout probability applied to every layer input.
        seed: Seed for weight initialisation and dropout.
    """

    def build_layer(self, in_feat, out_feat):
        return GATLayer(in_feat, out_feat, rng=self.rng)

    def preprocess(self, A):
        """Adjacency with self-loops: every node attends to itself and its neighbours."""
        return GraphUtils.add_self_loops(A)
