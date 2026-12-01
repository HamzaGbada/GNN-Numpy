"""
Full-batch training loop for semi-supervised node classification.

    trainer = Trainer(model, Adam(model, lr=0.01, weight_decay=5e-4), data)
    history = trainer.fit(epochs=200, patience=100)
    print(trainer.test())

Every epoch:
    1. training step on the labelled training nodes (dropout active),
    2. one evaluation forward pass (dropout off) scoring train/val nodes,
    3. the best epoch (highest validation accuracy, ties broken by lower
       validation loss) is checkpointed; its weights are restored at the end.
"""

from dataclasses import dataclass, field

from core.utils import GraphUtils


@dataclass
class History:
    train_loss: list = field(default_factory=list)
    train_acc: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    val_acc: list = field(default_factory=list)
    best_epoch: int = -1
    stopped_epoch: int = -1


class Trainer:
    """
    Args:
        model: A ``GNNModel``.
        optimizer: An optimizer bound to ``model`` (see ``core.optim``).
        data: A ``GraphData`` (X, A, y and train/val/test masks).
        verbose: Print one line every ``log_every`` epochs.
    """

    def __init__(self, model, optimizer, data, verbose=True, log_every=10):
        self.model = model
        self.optimizer = optimizer
        self.data = data
        self.verbose = verbose
        self.log_every = log_every

    def train_step(self):
        """One gradient step on the training nodes. Returns the training loss."""
        d = self.data
        self.model.train()
        logits = self.model.forward(d.X, d.A)
        loss, grad = GraphUtils.softmax_cross_entropy(logits, d.y, d.train_mask)
        self.model.backward(grad)
        self.optimizer.step()
        return loss

    def evaluate(self, masks=("train_mask", "val_mask", "test_mask")):
        """Loss and accuracy for each mask from a single evaluation-mode forward pass."""
        d = self.data
        self.model.eval()
        logits = self.model.forward(d.X, d.A)
        results = {}
        for name in masks:
            mask = getattr(d, name)
            split = name.replace("_mask", "")
            results[f"{split}_loss"] = GraphUtils.softmax_cross_entropy(logits, d.y, mask)[0]
            results[f"{split}_acc"] = GraphUtils.accuracy(logits, d.y, mask)
        return results

    def fit(self, epochs=200, patience=None):
        """
        Train for up to ``epochs`` epochs.

        Args:
            patience: Stop when the validation loss has not improved for this
                many epochs (None disables early stopping).

        Returns:
            History of per-epoch metrics. The model ends up with the weights of
            the best validation epoch.
        """
        history = History()
        best_key, best_state = None, None
        best_val_loss, since_improved = float("inf"), 0

        for epoch in range(epochs):
            self.train_step()
            m = self.evaluate(("train_mask", "val_mask"))
            for k in ("train_loss", "train_acc", "val_loss", "val_acc"):
                getattr(history, k).append(m[k])

            key = (m["val_acc"], -m["val_loss"])
            if best_key is None or key > best_key:
                best_key, best_state = key, self.model.state_dict()
                history.best_epoch = epoch

            if self.verbose and (epoch % self.log_every == 0 or epoch == epochs - 1):
                print(
                    f"epoch {epoch + 1:4d}  train_loss={m['train_loss']:.4f}  "
                    f"train_acc={m['train_acc']:.3f}  val_loss={m['val_loss']:.4f}  "
                    f"val_acc={m['val_acc']:.3f}"
                )

            if m["val_loss"] < best_val_loss:
                best_val_loss, since_improved = m["val_loss"], 0
            else:
                since_improved += 1
            if patience is not None and since_improved >= patience:
                if self.verbose:
                    print(f"early stopping at epoch {epoch + 1} (no val loss improvement in {patience} epochs)")
                break

        history.stopped_epoch = epoch
        self.model.load_state_dict(best_state)
        return history

    def test(self):
        """Metrics on every split with the current (best) weights."""
        return self.evaluate()
