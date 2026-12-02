"""
Edge-list view of a graph, for models whose messages live on edges (GAT).

A[i, j] != 0 means node i receives a message from node j, i.e. the edge j -> i
has destination ``dst = i`` and source ``src = j``. Edges are sorted by
destination, so the incoming edges of node i form the contiguous slice
``ptr[i]:ptr[i + 1]`` (the CSR layout). Per-node reductions over incoming
edges ("segments") are then single vectorised NumPy calls.

Every per-edge array has the edges on axis 0 and may carry extra axes
(e.g. one column per attention head).
"""

import numpy as np


class EdgeIndex:
    def __init__(self, dst, src, num_nodes):
        order = np.argsort(dst, kind="stable")
        self.dst = np.asarray(dst, dtype=np.int64)[order]
        self.src = np.asarray(src, dtype=np.int64)[order]
        self.num_nodes = int(num_nodes)

        counts = np.bincount(self.dst, minlength=self.num_nodes)
        self.ptr = np.concatenate([[0], np.cumsum(counts)])
        self._nonempty = counts > 0

        # the same edges grouped by source, for sums over outgoing edges
        self._by_src = np.argsort(self.src, kind="stable")
        counts_src = np.bincount(self.src, minlength=self.num_nodes)
        self._ptr_src = np.concatenate([[0], np.cumsum(counts_src)])
        self._nonempty_src = counts_src > 0

    @classmethod
    def from_adjacency(cls, A):
        """Every non-zero A[i, j] becomes the edge j -> i (dense array or scipy sparse)."""
        if hasattr(A, "tocoo"):
            coo = A.tocoo()
            keep = coo.data != 0
            return cls(coo.row[keep], coo.col[keep], A.shape[0])
        dst, src = np.nonzero(A)
        return cls(dst, src, A.shape[0])

    @property
    def num_edges(self):
        return len(self.dst)

    def segment_sum(self, values):
        """out[i] = sum of values over the incoming edges of i (0 if none). values: (E, ...)"""
        out = np.zeros((self.num_nodes,) + values.shape[1:], dtype=float)
        if self.num_edges:
            out[self._nonempty] = np.add.reduceat(values, self.ptr[:-1][self._nonempty], axis=0)
        return out

    def segment_max(self, values):
        """out[i] = max of values over the incoming edges of i (-inf if none). values: (E, ...)"""
        out = np.full((self.num_nodes,) + values.shape[1:], -np.inf)
        if self.num_edges:
            out[self._nonempty] = np.maximum.reduceat(values, self.ptr[:-1][self._nonempty], axis=0)
        return out

    def segment_softmax(self, e):
        """Softmax of the edge scores e (E, ...) over the incoming edges of every node."""
        exp_e = np.exp(e - self.segment_max(e)[self.dst])  # max-shift for stability
        return exp_e / self.segment_sum(exp_e)[self.dst]

    def scatter_src(self, values):
        """out[j] = sum of values over the outgoing edges of j (0 if none). values: (E, ...)"""
        out = np.zeros((self.num_nodes,) + values.shape[1:], dtype=float)
        if self.num_edges:
            out[self._nonempty_src] = np.add.reduceat(
                values[self._by_src], self._ptr_src[:-1][self._nonempty_src], axis=0
            )
        return out
