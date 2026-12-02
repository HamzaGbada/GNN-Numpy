import os
import sys

import numpy as np
import pytest

from core import get_model
from core.data.synthetic import circulant, constant_features, cycles_vs_triangles_pairs, regular_graphs
from core.graph_classification import GraphBatch, GraphClassifier
from core.utils import GraphUtils
from tests.gradcheck import grads_match, numerical_grad
from tests.test_gradients import randomize_biases

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
import graph_classification as demo  # noqa: E402


def small_batch(seed=0):
    rng = np.random.default_rng(seed)
    adj = [circulant(4, [1]), circulant(6, [1, 2]), circulant(5, [1])]
    feats = [rng.normal(size=(a.shape[0], 3)) for a in adj]
    return GraphBatch(adj, feats), np.eye(2)[[0, 1, 0]]


def test_batch_is_block_diagonal():
    batch, _ = small_batch()
    assert batch.A.shape == (15, 15) and batch.X.shape == (15, 3)
    np.testing.assert_array_equal(batch.ptr, [0, 4, 10, 15])
    np.testing.assert_array_equal(batch.graph_index, [0] * 4 + [1] * 6 + [2] * 5)
    dense = batch.A.toarray()
    assert dense[:4, 4:].sum() == 0 and dense[4:10, 10:].sum() == 0  # no edges between graphs


@pytest.mark.parametrize("op", ["sum", "mean"])
def test_pool_and_its_gradient(op):
    batch, _ = small_batch()
    H = np.random.default_rng(1).normal(size=(15, 2))
    pooled = batch.pool(H, op)
    expected = [H[0:4], H[4:10], H[10:15]]
    expected = [h.sum(0) if op == "sum" else h.mean(0) for h in expected]
    np.testing.assert_allclose(pooled, expected)

    R = np.random.default_rng(2).normal(size=pooled.shape)
    grad = batch.pool_backward(R, op)
    assert grads_match(grad, numerical_grad(lambda: float(np.sum(batch.pool(H, op) * R)), H))


@pytest.mark.parametrize("name,readout", [("GIN", "sum"), ("GCN", "mean"), ("GAT", "sum")])
def test_graph_classifier_gradients(name, readout):
    batch, y = small_batch()
    model = GraphClassifier(get_model(name, 3, 4, 2, layers=1, seed=0), readout)
    randomize_biases(model.gnn)

    def loss():
        return GraphUtils.softmax_cross_entropy(model.forward(batch.X, batch.A, batch), y)[0]

    _, g = GraphUtils.softmax_cross_entropy(model.forward(batch.X, batch.A, batch), y)
    model.backward(g)
    for layer, pname in model.parameters():
        assert grads_match(layer.grads[pname], numerical_grad(loss, layer.params[pname])), pname


def test_graph_classifier_is_permutation_invariant():
    rng = np.random.default_rng(0)
    A = circulant(7, [1, 3])
    X = rng.normal(size=(7, 3))
    perm = rng.permutation(7)
    model = GraphClassifier(get_model("GIN", 3, 4, 2, seed=0), "sum").eval()
    b1 = GraphBatch([A], [X])
    b2 = GraphBatch([A[np.ix_(perm, perm)]], [X[perm]])
    np.testing.assert_allclose(model.forward(b1.X, b1.A, b1), model.forward(b2.X, b2.A, b2))


def test_synthetic_tasks():
    rng = np.random.default_rng(0)
    adj, labels = regular_graphs(20, rng)
    for a, label in zip(adj, labels):
        np.testing.assert_array_equal(a.sum(1), 2 if label == 0 else 4)
    adj, labels = cycles_vs_triangles_pairs(20, rng)
    for a in adj:
        np.testing.assert_array_equal(a, a.T)
        np.testing.assert_array_equal(a.sum(1), 2)  # both classes are 2-regular
    assert all(f.shape == (a.shape[0], 1) for a, f in zip(adj, constant_features(adj)))


def test_sum_aggregation_beats_mean_and_wl_limit_holds():
    """The claims of docs/wl.md, on a small budget."""
    kw = dict(seed=0, epochs=80, num_train=60, num_test=60)
    assert demo.run("GIN", "sum", "regular", **kw) > 0.95
    assert demo.run("GraphSAGE", "mean", "regular", **kw) < 0.7
    assert demo.run("GIN", "sum", "wl-limit", **kw) < 0.7
