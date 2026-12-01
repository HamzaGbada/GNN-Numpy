import numpy as np
import pytest

from core.utils import GraphUtils
from tests.conftest import random_graph


def test_gcn_norm_matches_definition():
    A = random_graph(10)
    A_tilde = A + np.eye(10)
    D = np.diag(A_tilde.sum(1) ** -0.5)
    np.testing.assert_allclose(GraphUtils.gcn_norm(A), D @ A_tilde @ D)


def test_gcn_norm_is_low_pass():
    """Symmetric, spectrum in (-1, 1], top eigenvalue exactly 1."""
    P = GraphUtils.gcn_norm(random_graph(30, seed=3))
    np.testing.assert_allclose(P, P.T)
    eig = np.linalg.eigvalsh(P)
    assert eig.min() > -1.0
    assert np.isclose(eig.max(), 1.0)


def test_operators_handle_isolated_nodes():
    A = random_graph(6)
    A[5, :] = A[:, 5] = 0  # node 5 is isolated
    for op in (GraphUtils.gcn_norm, GraphUtils.mean_norm):
        P = op(A)
        assert np.all(np.isfinite(P))
    assert GraphUtils.gcn_norm(A)[5, 5] == 1.0      # only its self-loop
    assert np.all(GraphUtils.mean_norm(A)[5] == 0)  # no neighbours -> zero mean


def test_add_self_loops_is_idempotent():
    A = random_graph(5)
    once = GraphUtils.add_self_loops(A)
    np.testing.assert_array_equal(once, GraphUtils.add_self_loops(once))
    np.testing.assert_array_equal(np.diag(once), np.ones(5))
    assert np.all(np.diag(A) == 0), "input must not be modified"


def test_mean_norm_rows_sum_to_one():
    P = GraphUtils.mean_norm(random_graph(10))
    np.testing.assert_allclose(P.sum(1), 1.0)


def test_masked_softmax():
    e = np.array([[1.0, 2.0, 3.0], [0.5, -1.0, 7.0], [1.0, 1.0, 1.0]])
    mask = np.array([[1, 0, 1], [0, 0, 1], [0, 0, 0]])
    out = GraphUtils.masked_softmax(e, mask)
    np.testing.assert_allclose(out[0], [1 / (1 + np.e**2), 0, np.e**2 / (1 + np.e**2)])
    np.testing.assert_allclose(out[1], [0, 0, 1])
    np.testing.assert_array_equal(out[2], 0)  # empty row -> zeros, not NaN


def test_masked_softmax_ignores_edge_weights():
    e = np.array([[1.0, 2.0]])
    np.testing.assert_allclose(
        GraphUtils.masked_softmax(e, np.array([[0.3, 5.0]])), GraphUtils.softmax(e)
    )


def test_softmax_cross_entropy():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(6, 3)) * 50  # large values: must stay finite
    y = np.eye(3)[[0, 1, 2, 0, 1, 2]]
    mask = np.array([1, 1, 0, 0, 1, 0], dtype=bool)
    loss, grad = GraphUtils.softmax_cross_entropy(logits, y, mask)

    p = GraphUtils.softmax(logits)
    expected = -np.mean(np.log(np.sum(p * y, axis=1)[mask]))
    assert np.isfinite(loss)
    np.testing.assert_allclose(loss, expected, rtol=1e-6)
    np.testing.assert_allclose(grad[mask], (p[mask] - y[mask]) / 3)
    np.testing.assert_array_equal(grad[~mask], 0)


def test_accuracy():
    logits = np.array([[2.0, 1.0], [0.0, 3.0], [5.0, 0.0]])
    y = np.eye(2)[[0, 1, 1]]
    assert GraphUtils.accuracy(logits, y) == pytest.approx(2 / 3)
    assert GraphUtils.accuracy(logits, y, np.array([True, True, False])) == 1.0


def test_glorot_bounds():
    W = GraphUtils.glorot(100, 20, np.random.default_rng(0))
    assert W.shape == (100, 20)
    assert np.abs(W).max() <= np.sqrt(6 / 120)
