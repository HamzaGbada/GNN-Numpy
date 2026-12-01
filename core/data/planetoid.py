"""
Planetoid citation datasets (Cora, CiteSeer, PubMed) without PyTorch.

Reads the original files of Yang et al. (2016), https://github.com/kimiyoung/planetoid,
and reproduces the standard semi-supervised split used by Kipf & Welling (2017):
20 labelled nodes per class for training, 500 nodes for validation, 1000 for testing.

The raw files are Python-2 pickles of NumPy arrays and SciPy sparse matrices,
so SciPy is needed to *read* them. They are opened with a restricted unpickler
that only accepts the handful of classes these files contain.
"""

import os
import pickle
import urllib.request
import warnings
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

URL = "https://github.com/kimiyoung/planetoid/raw/master/data"
DATASETS = ("cora", "citeseer", "pubmed")
PARTS = ("x", "y", "tx", "ty", "allx", "ally", "graph", "test.index")


@dataclass
class GraphData:
    """A single graph for node classification."""

    X: np.ndarray            # node features (N, F)
    A: object                # adjacency (N, N): dense ndarray, or scipy CSR if sparse=True
    y: np.ndarray            # one-hot labels (N, C)
    train_mask: np.ndarray   # boolean (N,)
    val_mask: np.ndarray     # boolean (N,)
    test_mask: np.ndarray    # boolean (N,)
    name: str = ""

    @property
    def num_nodes(self):
        return self.X.shape[0]

    @property
    def num_features(self):
        return self.X.shape[1]

    @property
    def num_classes(self):
        return self.y.shape[1]

    @property
    def num_edges(self):
        """Number of undirected edges."""
        nnz = self.A.nnz if hasattr(self.A, "nnz") else int(np.count_nonzero(self.A))
        return nnz // 2

    def __repr__(self):
        return (
            f"GraphData({self.name}: nodes={self.num_nodes}, edges={self.num_edges}, "
            f"features={self.num_features}, classes={self.num_classes}, "
            f"train/val/test={self.train_mask.sum()}/{self.val_mask.sum()}/{self.test_mask.sum()})"
        )


# ----------------------------------------------------------------------
# Safe loading of the raw pickles
# ----------------------------------------------------------------------
def _allowed_globals():
    import scipy.sparse

    return {
        ("numpy", "dtype"): np.dtype,
        ("numpy", "ndarray"): np.ndarray,
        ("numpy.core.multiarray", "_reconstruct"): _reconstruct,
        ("numpy._core.multiarray", "_reconstruct"): _reconstruct,
        ("scipy.sparse.csr", "csr_matrix"): scipy.sparse.csr_matrix,
        ("scipy.sparse._csr", "csr_matrix"): scipy.sparse.csr_matrix,
        ("collections", "defaultdict"): defaultdict,
        ("__builtin__", "list"): list,
        ("builtins", "list"): list,
    }


def _reconstruct(cls, shape, dtype):
    """Replacement for numpy.core.multiarray._reconstruct (deprecated module path)."""
    return np.ndarray.__new__(cls, shape, dtype)


class _RestrictedUnpickler(pickle.Unpickler):
    """
    Unpickler that refuses every class except the ones Planetoid files use
    (both the legacy module paths in the original files and today's paths).
    """

    def find_class(self, module, name):
        allowed = _allowed_globals()
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a dataset file")
        return allowed[(module, name)]


def _load_pickle(path):
    with open(path, "rb") as f, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _RestrictedUnpickler(f, encoding="latin1").load()


def _download(name, raw_dir):
    os.makedirs(raw_dir, exist_ok=True)
    for part in PARTS:
        path = os.path.join(raw_dir, f"ind.{name}.{part}")
        if not os.path.exists(path):
            url = f"{URL}/ind.{name}.{part}"
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------
def load_planetoid(name="cora", root="data", normalize_features=True, sparse=False, download=True):
    """
    Load a Planetoid dataset with the standard public split.

    Args:
        name: "cora", "citeseer" or "pubmed" (case-insensitive).
        root: Directory holding the raw files under ``<root>/<name>/raw/``.
        normalize_features: Row-normalise X so every row sums to 1 (Kipf & Welling).
        sparse: Return A as a scipy CSR matrix instead of a dense array.
        download: Fetch missing raw files from the Planetoid GitHub repository.

    Returns:
        GraphData with X (N, F), A (N, N, symmetric, binary, no self-loops),
        one-hot y (N, C) and boolean train/val/test masks.
    """
    import scipy.sparse as sp

    name = name.lower()
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}. Available: {DATASETS}")

    raw_dir = os.path.join(root, name, "raw")
    if download:
        _download(name, raw_dir)

    def raw(part):
        return os.path.join(raw_dir, f"ind.{name}.{part}")

    x, y, tx, ty, allx, ally, graph = (
        _load_pickle(raw(p)) for p in ("x", "y", "tx", "ty", "allx", "ally", "graph")
    )
    test_idx = np.loadtxt(raw("test.index"), dtype=np.int64)
    test_idx_sorted = np.sort(test_idx)

    if name == "citeseer":
        # Some CiteSeer test nodes are isolated and missing from tx/ty:
        # insert all-zero rows for them so node indices stay aligned.
        full = np.arange(test_idx_sorted.min(), test_idx_sorted.max() + 1)
        tx_ext = sp.lil_matrix((len(full), tx.shape[1]))
        tx_ext[test_idx_sorted - full[0], :] = tx
        tx = tx_ext
        ty_ext = np.zeros((len(full), ty.shape[1]))
        ty_ext[test_idx_sorted - full[0], :] = ty
        ty = ty_ext

    # Test rows are stored in a shuffled order: put each one at its node index.
    X = sp.vstack((allx, tx)).tolil()
    X[test_idx, :] = X[test_idx_sorted, :]
    X = np.asarray(X.todense(), dtype=float)

    labels = np.vstack((ally, ty)).astype(float)
    labels[test_idx, :] = labels[test_idx_sorted, :]

    # Undirected, unweighted adjacency without self-loops.
    N = X.shape[0]
    rows = [i for i, nbrs in graph.items() for _ in nbrs]
    cols = [j for nbrs in graph.values() for j in nbrs]
    A = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N)).tocsr()
    A = A + A.T
    A.setdiag(0)
    A.eliminate_zeros()
    A.data[:] = 1.0

    def mask(idx):
        m = np.zeros(N, dtype=bool)
        m[idx] = True
        return m

    train_mask = mask(np.arange(y.shape[0]))
    val_mask = mask(np.arange(y.shape[0], min(y.shape[0] + 500, N)))
    test_mask = mask(test_idx_sorted)

    if normalize_features:
        row_sum = X.sum(axis=1, keepdims=True)
        X = np.divide(X, row_sum, out=np.zeros_like(X), where=row_sum > 0)

    return GraphData(
        X=X,
        A=A if sparse else A.toarray(),
        y=labels,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        name=name,
    )
