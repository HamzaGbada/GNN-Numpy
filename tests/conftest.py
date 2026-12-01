import numpy as np
import pytest


def random_graph(n=8, p=0.35, seed=0):
    """Small undirected graph: a path (so no node is isolated) plus random edges."""
    rng = np.random.default_rng(seed)
    A = (rng.random((n, n)) < p).astype(float)
    A = np.triu(A, 1)
    A[np.arange(n - 1), np.arange(1, n)] = 1.0
    return A + A.T


@pytest.fixture
def graph():
    rng = np.random.default_rng(42)
    n, f, c = 8, 4, 3
    A = random_graph(n)
    X = rng.normal(size=(n, f))
    y = np.eye(c)[rng.integers(0, c, n)]
    return X, A, y
