"""
Graph classification on synthetic tasks that illustrate docs/wl.md.

    python examples/graph_classification.py

Task "regular": 2-regular vs 4-regular graphs, constant node features.
    1-WL separates them (degrees differ). GIN's *sum* aggregation sees the
    degree; *mean* aggregation (GraphSAGE-mean) and GCN's symmetric
    normalisation map every node of a regular graph to the same vector,
    whatever the degree, so they stay at chance level.

Task "wl-limit": a cycle C_2m vs two disjoint cycles C_m + C_m.
    Both are 2-regular with the same size: 1-WL gives both graphs the same
    colours, so no message-passing GNN - GIN included - can tell them apart.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core import get_model  # noqa: E402
from core.data.synthetic import constant_features, cycles_vs_triangles_pairs, regular_graphs  # noqa: E402
from core.graph_classification import GraphBatch, GraphClassifier  # noqa: E402
from core.optim import Adam  # noqa: E402
from core.utils import GraphUtils  # noqa: E402

TASKS = {"regular": regular_graphs, "wl-limit": cycles_vs_triangles_pairs}
MODELS = [("GIN", "sum"), ("GraphSAGE", "mean"), ("GCN", "mean")]


def make_split(task, num_train, num_test, rng):
    adj, labels = TASKS[task](num_train + num_test, rng)
    feats = constant_features(adj)
    train = GraphBatch(adj[:num_train], feats[:num_train])
    test = GraphBatch(adj[num_train:], feats[num_train:])
    y = np.eye(2)[labels]
    return train, y[:num_train], test, y[num_train:]


def run(model_name, readout, task, seed=0, epochs=150, num_train=100, num_test=100, hidden=16):
    rng = np.random.default_rng(seed)
    train, y_train, test, y_test = make_split(task, num_train, num_test, rng)

    model = GraphClassifier(get_model(model_name, 1, hidden, 2, layers=1, seed=seed), readout)
    optimizer = Adam(model, lr=0.01)
    for _ in range(epochs):
        model.train()
        logits = model.forward(train.X, train.A, train)
        _, grad = GraphUtils.softmax_cross_entropy(logits, y_train)
        model.backward(grad)
        optimizer.step()

    model.eval()
    return GraphUtils.accuracy(model.forward(test.X, test.A, test), y_test)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=150)
    args = p.parse_args(argv)

    print(f"test accuracy, mean over {args.seeds} seeds (chance = 0.50)\n")
    print(f"{'model (aggregation / readout)':34s}" + "".join(f"{t:>12s}" for t in TASKS))
    results = {}
    for name, readout in MODELS:
        agg = {"GIN": "sum", "GraphSAGE": "mean", "GCN": "sym. norm"}[name]
        row = []
        for task in TASKS:
            accs = [run(name, readout, task, seed, args.epochs) for seed in range(args.seeds)]
            results[(name, task)] = float(np.mean(accs))
            row.append(f"{np.mean(accs):12.2f}")
        print(f"{f'{name} ({agg} / {readout})':34s}" + "".join(row))
    return results


if __name__ == "__main__":
    main()
