"""
Graph-level prediction: node GNN -> readout -> one prediction per graph.

    batch = GraphBatch(adjacencies, features)          # many graphs as one
    model = GraphClassifier(get_model("GIN", F, 16, C), readout="sum")
    logits = model.forward(batch.X, batch.A, batch)    # (num_graphs, C)

The readout pools the node outputs of each graph:

    sum:  h_G = sum_{i in G} h_i        (keeps multiset sizes: injective with GIN)
    mean: h_G = mean_{i in G} h_i       (forgets how many nodes / neighbours)
"""

import numpy as np


class GraphBatch:
    """
    Several graphs stored as one block-diagonal graph (no edges between graphs),
    so every node-level model runs on the whole batch at once.

    Attributes:
        X: Stacked node features (N_total, F)
        A: Block-diagonal adjacency, scipy CSR (N_total, N_total)
        graph_index: graph id of every node, (N_total,), non-decreasing
        ptr: node offsets, graph g owns nodes ptr[g]:ptr[g + 1]
        num_graphs
    """

    def __init__(self, adjacencies, features):
        import scipy.sparse as sp

        if len(adjacencies) != len(features):
            raise ValueError("one feature matrix per graph is required")
        sizes = np.array([a.shape[0] for a in adjacencies])
        if np.any(sizes == 0):
            raise ValueError("empty graphs are not supported")
        self.num_graphs = len(adjacencies)
        self.ptr = np.concatenate([[0], np.cumsum(sizes)])
        self.graph_index = np.repeat(np.arange(self.num_graphs), sizes)
        self.A = sp.block_diag([sp.csr_matrix(a) for a in adjacencies], format="csr")
        self.X = np.vstack(features).astype(float)

    def pool(self, H, op="sum"):
        """Readout: (N_total, F) node values -> (num_graphs, F) graph values."""
        pooled = np.add.reduceat(H, self.ptr[:-1], axis=0)
        if op == "mean":
            pooled = pooled / np.diff(self.ptr)[:, None]
        return pooled

    def pool_backward(self, grad, op="sum"):
        """Every node receives the gradient of its graph (divided by its size for mean)."""
        if op == "mean":
            grad = grad / np.diff(self.ptr)[:, None]
        return grad[self.graph_index]


class GraphClassifier:
    """
    Wraps any node-level ``GNNModel``: its per-node outputs are pooled per graph.

    The model's last layer gives one score vector per node; the readout sums
    (or averages) them, so the graph logits are a permutation-invariant
    function of the graph.
    """

    def __init__(self, gnn, readout="sum"):
        if readout not in ("sum", "mean"):
            raise ValueError("readout must be 'sum' or 'mean'")
        self.gnn = gnn
        self.readout = readout
        self._batch = None

    def forward(self, X, A, batch):
        self._batch = batch
        return batch.pool(self.gnn.forward(X, A), self.readout)

    def backward(self, grad_graph_logits):
        grad_nodes = self._batch.pool_backward(grad_graph_logits, self.readout)
        return self.gnn.backward(grad_nodes)

    # delegate the rest of the model interface (optimizers, checkpoints, modes)
    def parameters(self):
        return self.gnn.parameters()

    def train(self):
        self.gnn.train()
        return self

    def eval(self):
        self.gnn.eval()
        return self

    def state_dict(self):
        return self.gnn.state_dict()

    def load_state_dict(self, state):
        self.gnn.load_state_dict(state)
