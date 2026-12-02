from core.MLP_scratch.layers import LinearLayer
from core.MPNN_scratch.base import GNNModel


class MLP(GNNModel):
    """
    Multi-layer perceptron on the node features alone (the graph is ignored).

    A baseline: the gap between a GNN and this model is what the graph adds.
    Same arguments as every other model; ``A`` is accepted and unused.
    """

    def build_layer(self, in_feat, out_feat):
        return LinearLayer(in_feat, out_feat, rng=self.rng)

    def preprocess(self, A):
        return None
