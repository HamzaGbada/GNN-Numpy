import numpy as np

from core.GIN_scratch.layers import GINLayer
from core.MPNN_scratch.base import GNNModel


class GIN(GNNModel):
    """
    Graph Isomorphism Network for node classification.

    Args:
        in_feat, hid_feat, out_feat: Input, hidden and output (class) sizes.
        layers: Number of hidden-to-hidden layers (0 = 2-layer GIN).
        dropout: Dropout probability applied to every layer input.
        seed: Seed for weight initialisation and dropout.
    """

    def build_layer(self, in_feat, out_feat):
        return GINLayer(in_feat, out_feat, rng=self.rng)

    def preprocess(self, A):
        """Raw adjacency with any self-loops removed (self term is (1 + eps) H)."""
        A = np.array(A, dtype=float, copy=True)
        np.fill_diagonal(A, 0.0)
        return A
