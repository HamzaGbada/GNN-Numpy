import os
import pickle
from collections import defaultdict

import numpy as np
import pytest
import scipy.sparse as sp

from core.data import load_planetoid
from core.data.planetoid import _load_pickle


def write_planetoid(root, name="cora"):
    """
    Tiny dataset in the Planetoid format: 4 labelled nodes (0-3), 2 unlabelled
    'allx' nodes (4-5) - the first 500 after the labelled nodes form the
    validation split - and 3 test nodes (6-8) stored in shuffled order.
    """
    raw = os.path.join(root, name, "raw")
    os.makedirs(raw)
    F, C = 3, 2
    feats = np.arange(9 * F, dtype=float).reshape(9, F) + 1  # row i is unique
    labels = np.eye(C)[[0, 1, 0, 1, 1, 0, 1, 0, 1]]
    test_order = [8, 6, 7]  # test.index lists them shuffled; tx/ty follow this order

    def dump(part, obj):
        with open(os.path.join(raw, f"ind.{name}.{part}"), "wb") as f:
            pickle.dump(obj, f, protocol=4)

    dump("x", sp.csr_matrix(feats[:4]))
    dump("y", labels[:4])
    dump("allx", sp.csr_matrix(feats[:6]))
    dump("ally", labels[:6])
    # tx row k belongs to the k-th *sorted* test index; test.index says where it goes
    dump("tx", sp.csr_matrix(feats[sorted(test_order)][np.argsort(np.argsort(test_order))]))
    dump("ty", labels[sorted(test_order)][np.argsort(np.argsort(test_order))])
    graph = defaultdict(list, {0: [1, 0], 1: [2], 2: [3], 3: [4], 4: [5], 5: [6], 6: [7], 7: [8], 8: []})
    dump("graph", graph)
    with open(os.path.join(raw, f"ind.{name}.test.index"), "w") as f:
        f.write("\n".join(map(str, test_order)))
    return feats, labels


def test_load_planetoid_format(tmp_path):
    feats, labels = write_planetoid(tmp_path)
    d = load_planetoid("cora", root=tmp_path, normalize_features=False, download=False)

    np.testing.assert_array_equal(d.X, feats)
    np.testing.assert_array_equal(d.y, labels)
    np.testing.assert_array_equal(np.flatnonzero(d.train_mask), [0, 1, 2, 3])
    np.testing.assert_array_equal(np.flatnonzero(d.val_mask), [4, 5, 6, 7, 8])  # 500 > remaining
    np.testing.assert_array_equal(np.flatnonzero(d.test_mask), [6, 7, 8])

    A = d.A
    np.testing.assert_array_equal(A, A.T)
    assert np.all(np.diag(A) == 0), "self-loop 0->0 must be dropped"
    assert set(np.unique(A)) == {0.0, 1.0}
    assert d.num_edges == 8  # path 0-1-...-8


def test_feature_normalisation_and_sparse(tmp_path):
    write_planetoid(tmp_path)
    d = load_planetoid("cora", root=tmp_path, sparse=True, download=False)
    np.testing.assert_allclose(d.X.sum(1), 1.0)
    assert sp.issparse(d.A) and d.A.nnz == 16


def test_unknown_dataset():
    with pytest.raises(ValueError):
        load_planetoid("imagenet")


def test_restricted_unpickler_rejects_code(tmp_path):
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps(Evil(), protocol=4))
    with pytest.raises(pickle.UnpicklingError):
        _load_pickle(path)
