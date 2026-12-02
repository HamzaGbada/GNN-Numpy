import numpy as np

import train
from core import get_model
from core.data import GraphData
from core.optim import Adam
from core.trainer import Trainer
from tests.conftest import random_graph


def toy_data(n=40, seed=0):
    """Two communities with informative features."""
    rng = np.random.default_rng(seed)
    labels = np.repeat([0, 1], n // 2)
    A = random_graph(n, p=0.02, seed=seed)
    same = labels[:, None] == labels[None, :]
    A = np.maximum(A, (rng.random((n, n)) < 0.2) * same)
    A = np.triu(A, 1)
    A = A + A.T
    X = rng.normal(size=(n, 5)) + labels[:, None]
    idx = rng.permutation(n)
    masks = [np.isin(np.arange(n), idx[s]) for s in (slice(0, 10), slice(10, 20), slice(20, None))]
    return GraphData(X, A, np.eye(2)[labels], *masks, name="toy")


def test_fit_learns_and_restores_best_epoch():
    data = toy_data()
    model = get_model("GCN", 5, 8, 2, layers=0, dropout=0.5, seed=0)
    trainer = Trainer(model, Adam(model, lr=0.05), data, verbose=False)
    history = trainer.fit(epochs=60)

    assert len(history.val_acc) == 60
    assert history.train_loss[-1] < history.train_loss[0]
    # the restored weights are those of the best validation epoch
    assert trainer.evaluate()["val_acc"] == max(history.val_acc)
    assert trainer.test()["test_acc"] > 0.8


def test_early_stopping(monkeypatch):
    """Validation loss improves for 3 epochs then plateaus: stop `patience` epochs later."""
    data = toy_data()
    model = get_model("GCN", 5, 8, 2, layers=0, seed=0)
    trainer = Trainer(model, Adam(model, lr=0.01), data, verbose=False)
    val_losses = iter([3.0, 2.0, 1.0] + [1.5] * 100)
    monkeypatch.setattr(
        trainer, "evaluate",
        lambda masks=None: {"train_loss": 0.0, "train_acc": 0.0, "val_loss": next(val_losses), "val_acc": 0.5},
    )
    history = trainer.fit(epochs=100, patience=5)
    assert history.stopped_epoch == 2 + 5
    assert history.best_epoch == 2  # equal val_acc -> lowest val loss wins


def test_cli_end_to_end(tmp_path, monkeypatch):
    from tests.test_data import write_planetoid

    write_planetoid(tmp_path)
    monkeypatch.setattr(train, "load_planetoid",
                        lambda name, root, normalize_features, sparse: __import__("core.data", fromlist=["x"])
                        .load_planetoid(name, root=tmp_path, normalize_features=normalize_features,
                                        sparse=sparse, download=False))
    plot = tmp_path / "curves.png"
    accs = train.main(["--model", "GraphSAGE", "--epochs", "5", "--runs", "2", "--hidden", "4",
                       "--plot", str(plot), "--quiet"])
    assert len(accs) == 2
    assert plot.exists()
