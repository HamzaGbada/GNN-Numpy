"""
Synthetic graph-classification tasks that probe the theory of docs/wl.md.

All node features are the constant 1, so a model can only use structure.

* ``regular_graphs``: 2-regular (cycles) vs 4-regular (circulant) graphs of
  the same random sizes. 1-WL separates them after one refinement (the
  degree differs). Sum aggregation (GIN) sees the degree; mean aggregation
  (GraphSAGE-mean, GCN's normalisation) maps every node of a regular graph to
  the same vector whatever the degree, so it cannot.

* ``cycles_vs_triangles_pairs``: one cycle C_2m vs two disjoint cycles C_m.
  Both are 2-regular with the same number of nodes, so 1-WL produces the
  same colours for both and *no* message-passing GNN can separate them
  (Xu et al., 2019): every model should stay at chance level.
"""

import numpy as np


def circulant(n, offsets):
    """Adjacency of the circulant graph: i ~ i +- o (mod n) for every offset o."""
    A = np.zeros((n, n))
    idx = np.arange(n)
    for o in offsets:
        A[idx, (idx + o) % n] = 1.0
        A[(idx + o) % n, idx] = 1.0
    return A


def _shuffle(A, rng):
    """Random relabelling of the nodes: the task must not depend on node order."""
    perm = rng.permutation(A.shape[0])
    return A[np.ix_(perm, perm)]


def regular_graphs(num_graphs, rng, min_nodes=8, max_nodes=16):
    """Label 0: cycle C_n (2-regular). Label 1: circulant C_n(1, 2) (4-regular)."""
    adjacencies, labels = [], []
    for _ in range(num_graphs):
        n = int(rng.integers(min_nodes, max_nodes + 1))
        label = int(rng.integers(2))
        adjacencies.append(_shuffle(circulant(n, [1] if label == 0 else [1, 2]), rng))
        labels.append(label)
    return adjacencies, np.array(labels)


def cycles_vs_triangles_pairs(num_graphs, rng, min_half=3, max_half=8):
    """Label 0: one cycle C_2m. Label 1: two disjoint cycles C_m + C_m. Same n, same degrees."""
    adjacencies, labels = [], []
    for _ in range(num_graphs):
        m = int(rng.integers(min_half, max_half + 1))
        label = int(rng.integers(2))
        if label == 0:
            A = circulant(2 * m, [1])
        else:
            A = np.zeros((2 * m, 2 * m))
            A[:m, :m] = A[m:, m:] = circulant(m, [1])
        adjacencies.append(_shuffle(A, rng))
        labels.append(label)
    return adjacencies, np.array(labels)


def constant_features(adjacencies):
    """One constant feature per node."""
    return [np.ones((a.shape[0], 1)) for a in adjacencies]
