"""APPNP, MLP, DropEdge and PairNorm."""

import numpy as np
import pytest
import scipy.sparse as sp

from core import MODEL_REGISTRY, get_model
from core.APPNP_scratch.layers import APPNPPropagation
from core.utils import GraphUtils, PairNorm
from tests.conftest import random_graph
from tests.gradcheck import grads_match, numerical_grad
from tests.test_gradients import randomize_biases

MODELS = sorted(MODEL_REGISTRY)


# ----------------------------------------------------------------------
# APPNP / MLP
# ----------------------------------------------------------------------
def test_appnp_converges_to_personalized_pagerank():
    """For large K, Z = alpha (I - (1 - alpha) A_hat)^{-1} H."""
    rng = np.random.default_rng(0)
    A = random_graph(10)
    P = GraphUtils.gcn_norm(A)
    H = rng.normal(size=(10, 3))
    alpha = 0.2
    layer = APPNPPropagation(K=200, alpha=alpha)
    exact = alpha * np.linalg.solve(np.eye(10) - (1 - alpha) * P, H)
    np.testing.assert_allclose(layer.forward(H, P), exact, atol=1e-10)


def test_appnp_structure():
    model = get_model("APPNP", 6, 8, 3, layers=1, K=5, alpha=0.3, dropout=0.5)
    assert len(model.layers) == 4  # 3 linear layers + propagation
    assert [model.uses_activation(i) for i in range(4)] == [True, True, False, False]
    assert [model.uses_dropout(i) for i in range(4)] == [True, True, True, False]
    assert model.layers[-1].params == {}


def test_mlp_ignores_the_graph(graph):
    X, A, y = graph
    model = get_model("MLP", X.shape[1], 6, y.shape[1], seed=0)
    np.testing.assert_array_equal(model.forward(X, A), model.forward(X, np.zeros_like(A)))


# ----------------------------------------------------------------------
# PairNorm
# ----------------------------------------------------------------------
def test_pairnorm_properties():
    X = np.random.default_rng(0).normal(size=(9, 4)) * 5 + 3
    Y = PairNorm(scale=2.0).forward(X)
    np.testing.assert_allclose(Y.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(np.mean(np.sum(Y**2, axis=1)), 4.0, rtol=1e-5)  # s^2


def test_pairnorm_gradient():
    rng = np.random.default_rng(1)
    X, R = rng.normal(size=(7, 3)), rng.normal(size=(7, 3))
    norm = PairNorm(scale=1.5)

    def loss():
        return float(np.sum(norm.forward(X) * R))

    loss()
    dX = norm.backward(R)
    assert grads_match(dX, numerical_grad(loss, X))


@pytest.mark.parametrize("name", MODELS)
def test_model_gradients_with_pairnorm(name, graph):
    X, A, y = graph
    model = get_model(name, X.shape[1], 5, y.shape[1], layers=1, norm="pairnorm", seed=0)
    randomize_biases(model)

    def loss():
        return GraphUtils.softmax_cross_entropy(model.forward(X, A), y)[0]

    _, g = GraphUtils.softmax_cross_entropy(model.forward(X, A), y)
    model.backward(g)
    for layer, pname in model.parameters():
        assert grads_match(layer.grads[pname], numerical_grad(loss, layer.params[pname])), f"{name}.{pname}"


# ----------------------------------------------------------------------
# DropEdge
# ----------------------------------------------------------------------
@pytest.mark.parametrize("to_sparse", [False, True])
def test_drop_edges(to_sparse):
    A = random_graph(60, p=0.3, seed=1)
    np.fill_diagonal(A, 1.0)
    M = sp.csr_matrix(A) if to_sparse else A
    out = GraphUtils.drop_edges(M, 0.5, np.random.default_rng(0))
    out = out.toarray() if to_sparse else out

    np.testing.assert_array_equal(out, out.T)                 # still undirected
    np.testing.assert_array_equal(np.diag(out), 1.0)          # self-loops kept
    assert np.all(out <= A)                                   # only removes edges
    kept = (np.triu(out, 1).sum()) / np.triu(A, 1).sum()
    assert 0.4 < kept < 0.6


def test_drop_edges_zero_probability_keeps_everything():
    A = random_graph(20)
    np.testing.assert_array_equal(GraphUtils.drop_edges(A, 0.0, np.random.default_rng(0)), A)


@pytest.mark.parametrize("name", ["GCN", "GAT", "GraphSAGE", "APPNP"])
def test_model_gradients_with_drop_edge(name, graph):
    """With the thinned graph replayed, backward is the exact gradient."""
    X, A, y = graph
    model = get_model(name, X.shape[1], 5, y.shape[1], layers=1, drop_edge=0.3, seed=0)
    randomize_biases(model)
    state = model.rng.bit_generator.state

    def loss():
        model.rng.bit_generator.state = state
        return GraphUtils.softmax_cross_entropy(model.forward(X, A), y)[0]

    model.rng.bit_generator.state = state
    _, g = GraphUtils.softmax_cross_entropy(model.forward(X, A), y)
    model.backward(g)
    for layer, pname in model.parameters():
        assert grads_match(layer.grads[pname], numerical_grad(loss, layer.params[pname])), f"{name}.{pname}"


def test_drop_edge_only_in_training(graph):
    X, A, y = graph
    model = get_model("GCN", X.shape[1], 5, y.shape[1], drop_edge=0.5, seed=0)
    assert not np.allclose(model.forward(X, A), model.forward(X, A))  # new graph each pass
    model.eval()
    np.testing.assert_array_equal(model.forward(X, A), model.forward(X, A))


def test_invalid_extension_arguments():
    with pytest.raises(ValueError):
        get_model("GCN", 4, 4, 2, drop_edge=1.0)
    with pytest.raises(ValueError):
        get_model("GCN", 4, 4, 2, norm="layernorm")
    with pytest.raises(ValueError):
        get_model("APPNP", 4, 4, 2, K=0)
