"""
Phase 3: vectorised GAT and sparse adjacency support.

* The edge-list GAT must equal the textbook dense formulation.
* Every model must give the same logits and gradients for a dense ndarray
  and a scipy.sparse adjacency.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from core import MODEL_REGISTRY, get_model
from core.GAT_scratch.layers import GATLayer
from core.graph import EdgeIndex
from core.utils import GraphUtils
from tests.conftest import random_graph
from tests.gradcheck import grads_match, numerical_grad
from tests.test_gradients import randomize_biases

MODELS = sorted(MODEL_REGISTRY)


# ----------------------------------------------------------------------
# EdgeIndex
# ----------------------------------------------------------------------
def test_edge_index_orientation_and_order():
    A = np.array([[0, 1, 1], [0, 0, 0], [1, 0, 0]], dtype=float)  # node 1 has no incoming edge
    ei = EdgeIndex.from_adjacency(A)
    np.testing.assert_array_equal(ei.dst, [0, 0, 2])
    np.testing.assert_array_equal(ei.src, [1, 2, 0])
    np.testing.assert_array_equal(ei.ptr, [0, 2, 2, 3])
    ei_sparse = EdgeIndex.from_adjacency(sp.csr_matrix(A))
    np.testing.assert_array_equal(ei_sparse.dst, ei.dst)
    np.testing.assert_array_equal(ei_sparse.src, ei.src)


def test_segment_ops_with_empty_segments():
    A = np.array([[0, 1, 1], [0, 0, 0], [1, 0, 0]], dtype=float)
    ei = EdgeIndex.from_adjacency(A)
    v = np.array([1.0, 3.0, 5.0])
    np.testing.assert_array_equal(ei.segment_sum(v), [4.0, 0.0, 5.0])
    np.testing.assert_array_equal(ei.segment_sum(np.c_[v, 2 * v]), [[4, 8], [0, 0], [5, 10]])
    np.testing.assert_array_equal(ei.segment_max(v), [3.0, -np.inf, 5.0])
    soft = ei.segment_softmax(np.array([0.0, np.log(3.0), 100.0]))
    np.testing.assert_allclose(soft, [0.25, 0.75, 1.0])


# ----------------------------------------------------------------------
# GAT: edge-list implementation == dense textbook formulation
# ----------------------------------------------------------------------
def dense_gat(layer, X, A_with_loops):
    """H' = softmax_masked(LeakyReLU(s_l 1^T + 1 s_r^T)) (X W) + b, with explicit N x N matrices."""
    Z = X @ layer.W
    F = Z.shape[1]
    E = GraphUtils.leaky_relu((Z @ layer.a[:F]) + (Z @ layer.a[F:]).T, layer.alpha)  # (N, N)
    E = np.where(A_with_loops != 0, E, -np.inf)
    att = np.exp(E - E.max(axis=1, keepdims=True))
    att = att / att.sum(axis=1, keepdims=True)
    return att @ Z + layer.bias


def test_gat_matches_dense_formulation():
    rng = np.random.default_rng(0)
    A = random_graph(12, seed=4)
    X = rng.normal(size=(12, 5))
    model = get_model("GAT", 5, 4, 3, layers=0, seed=0)
    P = model.preprocess(A)
    layer = GATLayer(5, 4, rng=rng)
    np.testing.assert_allclose(layer.forward(X, P), dense_gat(layer, X, GraphUtils.add_self_loops(A)))


# ----------------------------------------------------------------------
# Sparse == dense
# ----------------------------------------------------------------------
def test_sparse_operators_match_dense():
    A = random_graph(10, seed=2)
    A[3, :] = A[:, 3] = 0  # isolated node
    S = sp.csr_matrix(A)
    for op in (GraphUtils.add_self_loops, GraphUtils.gcn_norm, GraphUtils.mean_norm):
        out = op(S)
        assert sp.issparse(out), op.__name__
        np.testing.assert_allclose(out.toarray(), op(A), err_msg=op.__name__)
    np.testing.assert_allclose(GraphUtils.degree(S), GraphUtils.degree(A))


@pytest.mark.parametrize("name", MODELS)
def test_sparse_and_dense_models_agree(name, graph):
    X, A, y = graph
    S = sp.csr_matrix(A)
    dense = get_model(name, X.shape[1], 5, y.shape[1], layers=1, seed=0)
    sparse = get_model(name, X.shape[1], 5, y.shape[1], layers=1, seed=0)

    out_d, out_s = dense.forward(X, A), sparse.forward(X, S)
    assert isinstance(out_s, np.ndarray)
    np.testing.assert_allclose(out_s, out_d)

    _, g = GraphUtils.softmax_cross_entropy(out_d, y)
    np.testing.assert_allclose(sparse.backward(g, input_grad=True), dense.backward(g, input_grad=True))
    for (ld, n), (ls, _) in zip(dense.parameters(), sparse.parameters()):
        # atol: some gradients are exactly 0 in theory and ~1e-18 in floating point
        np.testing.assert_allclose(ls.grads[n], ld.grads[n], atol=1e-12, err_msg=f"{name}.{n}")


@pytest.mark.parametrize("name", MODELS)
def test_sparse_gradients(name, graph):
    X, A, y = graph
    S = sp.csr_matrix(A)
    model = get_model(name, X.shape[1], 5, y.shape[1], layers=1, seed=2)

    def loss():
        return GraphUtils.softmax_cross_entropy(model.forward(X, S), y)[0]

    _, g = GraphUtils.softmax_cross_entropy(model.forward(X, S), y)
    model.backward(g)
    for layer, pname in model.parameters():
        assert grads_match(layer.grads[pname], numerical_grad(loss, layer.params[pname])), f"{name}.{pname}"


def test_gat_isolated_node_attends_to_itself():
    rng = np.random.default_rng(0)
    A = random_graph(6)
    A[5, :] = A[:, 5] = 0
    X = rng.normal(size=(6, 3))
    model = get_model("GAT", 3, 4, 2, layers=0, seed=0)
    out = model.forward(X, A)
    assert np.all(np.isfinite(out))
    layer = model.layers[0]
    att = layer.attention[model.operator(A).dst == 5]
    np.testing.assert_allclose(att.ravel(), [1.0])


# ----------------------------------------------------------------------
# Multi-head GAT
# ----------------------------------------------------------------------
def test_scatter_src_and_multicolumn_segments():
    A = np.array([[0, 1, 1], [0, 0, 0], [1, 0, 0]], dtype=float)  # edges 1->0, 2->0, 0->2
    ei = EdgeIndex.from_adjacency(A)
    v = np.array([[1.0, 10.0], [3.0, 30.0], [5.0, 50.0]])
    np.testing.assert_array_equal(ei.scatter_src(v), [[5, 50], [1, 10], [3, 30]])
    np.testing.assert_array_equal(ei.segment_max(v), [[3, 30], [-np.inf, -np.inf], [5, 50]])
    np.testing.assert_allclose(ei.segment_softmax(v)[:, 0], [1 / (1 + np.e**2), np.e**2 / (1 + np.e**2), 1.0])


@pytest.mark.parametrize("concat", [True, False])
def test_multihead_gat_matches_per_head_dense(concat):
    rng = np.random.default_rng(1)
    A = random_graph(10, seed=5)
    X = rng.normal(size=(10, 4))
    layer = GATLayer(4, 3, heads=3, concat=concat, rng=rng)
    out = layer.forward(X, get_model("GAT", 4, 3, 2, layers=0).preprocess(A))

    heads = []
    for h in range(3):
        single = GATLayer(4, 3, heads=1, rng=rng)
        single.W[:] = layer.W[:, 3 * h : 3 * h + 3]
        single.a[:] = layer.a[:, h : h + 1]
        heads.append(dense_gat(single, X, GraphUtils.add_self_loops(A)))
    expected = np.concatenate(heads, axis=1) if concat else np.mean(heads, axis=0)
    np.testing.assert_allclose(out, expected + layer.bias)


@pytest.mark.parametrize("attn_dropout", [0.0, 0.4])
def test_multihead_gat_gradients(attn_dropout, graph):
    X, A, y = graph
    X = X.copy()
    model = get_model("GAT", X.shape[1], 3, y.shape[1], layers=1, heads=3, out_heads=2,
                      attn_dropout=attn_dropout, seed=0)
    assert model.layers[1].W.shape == (9, 9)
    randomize_biases(model)
    state = model.rng.bit_generator.state

    def loss():
        model.rng.bit_generator.state = state  # replay attention-dropout masks
        return GraphUtils.softmax_cross_entropy(model.forward(X, A), y)[0]

    model.rng.bit_generator.state = state
    _, g = GraphUtils.softmax_cross_entropy(model.forward(X, A), y)
    dX = model.backward(g, input_grad=True)
    for layer, pname in model.parameters():
        assert grads_match(layer.grads[pname], numerical_grad(loss, layer.params[pname])), pname
    assert grads_match(dX, numerical_grad(loss, X))
