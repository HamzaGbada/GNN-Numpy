"""
Train a NumPy GNN on a Planetoid citation graph (Cora, CiteSeer, PubMed).

Examples:
    python train.py                                   # 2-layer GCN on Cora
    python train.py --model GraphSAGE --dataset citeseer
    python train.py --model GIN --runs 10             # mean +- std over 10 seeds
    python train.py --plot results/gcn_cora.png       # save learning curves
    python train.py --dense                           # dense N x N adjacency (same results)
    python train.py --model GAT --heads 8 --hidden 8 --dropout 0.6 --attn-dropout 0.6 --lr 0.005
    python train.py --model APPNP --hidden 64 --K 10 --alpha 0.1 --weight-decay 5e-3
    python train.py --model GCN --layers 14 --norm pairnorm --drop-edge 0.3   # deep GCN
"""

import argparse
import os
import time

import numpy as np

from core import MODEL_REGISTRY, get_model
from core.data import load_planetoid
from core.optim import SGD, Adam
from core.trainer import Trainer

OPTIMIZERS = {"adam": Adam, "sgd": SGD}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=sorted(MODEL_REGISTRY), default="GCN")
    p.add_argument("--dataset", choices=["cora", "citeseer", "pubmed"], default="cora")
    p.add_argument("--root", default="data", help="dataset directory (default: data)")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=None,
                   help="early stopping on validation loss (default: off)")
    p.add_argument("--optimizer", choices=sorted(OPTIMIZERS), default="adam")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--hidden", type=int, default=16, help="hidden dimension")
    p.add_argument("--layers", type=int, default=0,
                   help="number of hidden-to-hidden layers (0 = 2-layer model)")
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--drop-edge", type=float, default=0.0, help="DropEdge probability (training only)")
    p.add_argument("--norm", choices=["pairnorm"], default=None, help="normalisation after hidden layers")
    g = p.add_argument_group("model-specific options")
    g.add_argument("--heads", type=int, default=1, help="GAT: attention heads per hidden layer")
    g.add_argument("--out-heads", type=int, default=1, help="GAT: attention heads in the output layer")
    g.add_argument("--attn-dropout", type=float, default=0.0, help="GAT: dropout on attention coefficients")
    g.add_argument("--K", type=int, default=10, help="APPNP: propagation steps")
    g.add_argument("--alpha", type=float, default=0.1, help="APPNP: teleport probability")
    p.add_argument("--seed", type=int, default=0, help="seed of the first run")
    p.add_argument("--runs", type=int, default=1, help="repeat with seeds seed, seed+1, ...")
    p.add_argument("--no-feature-norm", action="store_true", help="keep raw (unnormalised) features")
    p.add_argument("--dense", action="store_true",
                   help="use a dense N x N adjacency instead of scipy.sparse (same results, slower, "
                        "O(N^2) memory: avoid on PubMed)")
    p.add_argument("--plot", metavar="PATH", help="save learning curves of the last run to PATH")
    p.add_argument("--quiet", action="store_true", help="only print the final results")
    return p.parse_args(argv)


def model_kwargs(args):
    """Options that only some models accept."""
    if args.model == "GAT":
        return {"heads": args.heads, "out_heads": args.out_heads, "attn_dropout": args.attn_dropout}
    if args.model == "APPNP":
        return {"K": args.K, "alpha": args.alpha}
    return {}


def save_plot(history, path, title):
    import matplotlib

    matplotlib.use("Agg")  # never block or require a display
    from matplotlib import pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    epochs = np.arange(1, len(history.train_loss) + 1)
    ax1.plot(epochs, history.train_loss, label="train")
    ax1.plot(epochs, history.val_loss, label="validation")
    ax1.set(xlabel="epoch", ylabel="cross-entropy", title="Loss")
    ax2.plot(epochs, history.train_acc, label="train")
    ax2.plot(epochs, history.val_acc, label="validation")
    ax2.axvline(history.best_epoch + 1, color="gray", linestyle="--", label="best epoch")
    ax2.set(xlabel="epoch", ylabel="accuracy", title="Accuracy")
    for ax in (ax1, ax2):
        ax.grid(True)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved learning curves to {path}")


def main(argv=None):
    args = parse_args(argv)
    data = load_planetoid(
        args.dataset, root=args.root, normalize_features=not args.no_feature_norm, sparse=not args.dense
    )
    print(data)

    test_accs = []
    for run in range(args.runs):
        seed = args.seed + run
        model = get_model(
            args.model, data.num_features, args.hidden, data.num_classes,
            layers=args.layers, dropout=args.dropout, seed=seed,
            drop_edge=args.drop_edge, norm=args.norm, **model_kwargs(args),
        )
        optimizer = OPTIMIZERS[args.optimizer](model, lr=args.lr, weight_decay=args.weight_decay)
        trainer = Trainer(model, optimizer, data, verbose=not args.quiet and args.runs == 1)

        start = time.perf_counter()
        history = trainer.fit(args.epochs, patience=args.patience)
        elapsed = time.perf_counter() - start
        result = trainer.test()
        test_accs.append(result["test_acc"])

        print(
            f"run {run + 1}/{args.runs} (seed {seed}): best epoch {history.best_epoch + 1}, "
            f"val_acc={result['val_acc']:.3f}, test_acc={result['test_acc']:.3f}, "
            f"{1000 * elapsed / (history.stopped_epoch + 1):.1f} ms/epoch"
        )

    if args.runs > 1:
        print(f"test accuracy over {args.runs} runs: "
              f"{100 * np.mean(test_accs):.1f} +- {100 * np.std(test_accs):.1f} %")
    if args.plot:
        save_plot(history, args.plot, f"{args.model} on {args.dataset}")
    return test_accs


if __name__ == "__main__":
    main()
