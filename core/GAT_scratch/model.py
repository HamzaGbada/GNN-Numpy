from core.GAT_scratch.layers import GATLayer
from core.graph import EdgeIndex
from core.MPNN_scratch.base import GNNModel
from core.utils import GraphUtils


class GAT(GNNModel):
    """
    Graph Attention Network.

    Hidden layers use ``heads`` attention heads of size ``hid_feat`` whose
    outputs are concatenated (width heads * hid_feat); the output layer uses
    ``out_heads`` heads that are averaged. Velickovic et al. use heads=8,
    hid_feat=8, out_heads=1, dropout=0.6, attn_dropout=0.6 on Cora.

    Args:
        in_feat, hid_feat, out_feat: Input, hidden (per head) and output sizes.
        layers: Number of hidden-to-hidden layers (0 = 2-layer GAT).
        heads: Attention heads in every hidden layer.
        out_heads: Attention heads in the output layer (averaged).
        attn_dropout: Dropout on the attention coefficients (training only).
        Other arguments: as every GNNModel.
    """

    def __init__(self, in_feat, hid_feat, out_feat, layers=1, heads=1, out_heads=1, attn_dropout=0.0, **kwargs):
        self.heads = heads
        self.out_heads = out_heads
        self.attn_dropout = attn_dropout
        super().__init__(in_feat, hid_feat, out_feat, layers=layers, **kwargs)

    def build_layer(self, in_feat, out_feat, heads=1, concat=True):
        return GATLayer(in_feat, out_feat, heads=heads, concat=concat,
                        attn_dropout=self.attn_dropout, rng=self.rng)

    def build_layers(self, in_feat, hid_feat, out_feat, layers):
        width = self.heads * hid_feat  # concatenated heads
        stack = [self.build_layer(in_feat, hid_feat, self.heads)]
        stack += [self.build_layer(width, hid_feat, self.heads) for _ in range(layers)]
        stack.append(self.build_layer(width, out_feat, self.out_heads, concat=False))
        return stack

    def preprocess(self, A):
        """
        Edge list of A with self-loops: every node attends to itself and its
        neighbours. Only the pattern of A is used, not its edge weights.
        """
        return EdgeIndex.from_adjacency(GraphUtils.add_self_loops(A))
