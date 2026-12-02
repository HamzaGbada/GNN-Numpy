"""
Abstract MPNN (Message Passing Neural Network) building blocks.

Two Template Method classes live here:

* ``MPNNLayer`` - one message-passing layer. ``forward()`` fixes the order
  message -> aggregate -> update; subclasses fill in the three steps and the
  matching ``backward()``.

* ``GNNModel`` - a stack of MPNN layers. ``forward()``/``backward()`` fix the
  layer loop (dropout -> layer -> ReLU, and the exact reverse for gradients);
  subclasses only say which layer to build and how to pre-process the graph.

Training is split in three explicit, independent steps:

    logits = model.forward(X, A)                       # 1. forward
    loss, grad = GraphUtils.softmax_cross_entropy(...) # 2. loss + dL/dlogits
    model.backward(grad)                               # 3a. compute gradients
    optimizer.step()                                   # 3b. update parameters

``backward()`` never modifies parameters, so the gradients it returns are
exactly dL/dtheta and can be checked against finite differences.
"""

from abc import ABC, abstractmethod

import numpy as np

from core.utils import GraphUtils


class MPNNLayer(ABC):
    """
    Abstract base class for Message Passing Neural Network layers.

    Implements the Template Method pattern where forward() orchestrates
    the message passing steps, while subclasses provide specific implementations.

    Attributes:
        X: Cached input node features from forward pass
        A: Cached graph operator from forward pass (the output of
           ``GNNModel.preprocess``, e.g. the normalised adjacency for GCN)
        messages: Cached messages from message() step
        aggregated: Cached aggregated messages from aggregate() step
        params: name -> learnable array (updated in place by an optimizer)
        grads: name -> dL/dparam, filled by backward()
        buffers: name -> non-learnable state (e.g. BatchNorm running stats)
        decay: names of the params that receive weight decay
        training: True in training mode, False in evaluation mode
    """

    def __init__(self):
        self.X = None
        self.A = None
        self.messages = None
        self.aggregated = None

        self.params = {}
        self.grads = {}
        self.buffers = {}
        self.decay = set()
        self.training = True

    def add_param(self, name, value, decay=True):
        """Register a learnable array and return it (so it can be kept as an attribute)."""
        self.params[name] = value
        if decay:
            self.decay.add(name)
        return value

    def forward(self, X, A):
        """
        Template Method implementing the MPNN forward pass.

        Orchestrates the three-step message passing:
        1. message() - Construct messages from node features
        2. aggregate() - Aggregate messages from neighbors
        3. update() - Update node representations

        Args:
            X: Node feature matrix of shape (N, F_in)
            A: Graph operator of shape (N, N) (see ``GNNModel.preprocess``)

        Returns:
            Updated node representations of shape (N, F_out)
        """
        self.X = X
        self.A = A

        self.messages = self.message(X, A)
        self.aggregated = self.aggregate(self.messages, A)
        out = self.update(self.aggregated)
        return out

    @abstractmethod
    def message(self, X, A):
        """
        Construct messages from node features.

        Args:
            X: Node feature matrix of shape (N, F_in)
            A: Graph operator of shape (N, N)

        Returns:
            Messages to be aggregated
        """

    @abstractmethod
    def aggregate(self, messages, A):
        """
        Aggregate messages from neighboring nodes.

        Args:
            messages: Messages from message() step
            A: Graph operator of shape (N, N)

        Returns:
            Aggregated neighbor information
        """

    @abstractmethod
    def update(self, aggregated):
        """
        Update node representations based on aggregated messages.

        Args:
            aggregated: Aggregated information from aggregate() step

        Returns:
            Updated node representations of shape (N, F_out)
        """

    @abstractmethod
    def backward(self, grad_out, input_grad=True):
        """
        Compute gradients of the loss for this layer. Does NOT update parameters.

        Must store dL/dparam in ``self.grads`` (one entry per key of
        ``self.params``) and return the gradient with respect to the input
        features so it can flow into the previous layer.

        Args:
            grad_out: Gradient of the loss with respect to this layer's output
            input_grad: If False, skip computing dL/dX and return None. The
                model uses this for its first layer, whose input is the data.

        Returns:
            Gradient with respect to the input features X, shape (N, F_in)
        """


class GNNModel(ABC):
    """
    A stack of MPNN layers trained for node classification.

    Architecture (``layers`` = number of hidden-to-hidden layers):

        in_feat -> hid_feat -> (hid_feat -> hid_feat) x layers -> out_feat

    so ``layers=0`` is the classic 2-layer GNN. Every layer except the last is
    followed by a ReLU; the last layer returns raw logits (apply softmax in
    the loss). Dropout, if enabled, is applied to the input of every layer.

    Subclasses implement:
        build_layer(in_feat, out_feat) -> MPNNLayer
        preprocess(A) -> graph operator handed to every layer (optional hook)
    """

    def __init__(self, in_feat, hid_feat, out_feat, layers=1, dropout=0.0, seed=None):
        if layers < 0:
            raise ValueError("layers (number of hidden layers) must be >= 0")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.rng = np.random.default_rng(seed)
        self.dropout = dropout
        self.training = True

        dims = [in_feat] + [hid_feat] * (layers + 1) + [out_feat]
        # One independent layer object per depth: layers never share caches.
        self.layers = [
            self.build_layer(d_in, d_out) for d_in, d_out in zip(dims[:-1], dims[1:])
        ]

        self._graph = None      # the adjacency the cached operator was built from
        self._operator = None   # cached preprocess(A)
        self._caches = []       # per-layer (dropout_mask, relu_mask)

    # ------------------------------------------------------------------
    # Hooks for subclasses
    # ------------------------------------------------------------------
    @abstractmethod
    def build_layer(self, in_feat, out_feat):
        """Create one layer. Use ``self.rng`` for any random initialisation."""

    def preprocess(self, A):
        """
        Turn the raw adjacency matrix into the operator every layer receives.

        Called once per graph (the result is cached), so expensive
        normalisation is never repeated per layer or per epoch.
        """
        return A

    # ------------------------------------------------------------------
    # Template methods
    # ------------------------------------------------------------------
    def operator(self, A):
        """Return preprocess(A), recomputing it only when a different A is passed."""
        if A is not self._graph:
            self._graph = A
            self._operator = self.preprocess(A)
        return self._operator

    def forward(self, X, A):
        """
        Args:
            X: Node features (N, F_in)
            A: Raw adjacency matrix (N, N). It is pre-processed once and
               cached by identity, so do not modify it in place between calls.

        Returns:
            Logits (N, out_feat).
        """
        P = self.operator(A)
        self._caches = []
        H = X
        last = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            drop_mask = None
            if self.training and self.dropout > 0:
                # inverted dropout: keep each entry with prob. 1 - p, rescale by 1 / (1 - p)
                keep = 1.0 - self.dropout
                drop_mask = self.rng.random(H.shape, dtype=np.float32) < keep
                H = H * drop_mask * (1.0 / keep)

            H = layer.forward(H, P)

            relu_mask = None
            if i < last:
                relu_mask = H > 0
                H = H * relu_mask
            self._caches.append((drop_mask, relu_mask))
        return H

    def backward(self, grad_logits, input_grad=False):
        """
        Back-propagate dL/dlogits through every layer (chain rule in reverse).

        Fills ``layer.grads`` for every layer; parameters are NOT modified.

        Args:
            grad_logits: dL/dlogits, shape (N, out_feat).
            input_grad: Also compute dL/dX for the input features (not needed
                for training; skipping it saves an (N, F_in) product).

        Returns:
            dL/dX if ``input_grad`` else None.
        """
        grad = grad_logits
        keep = 1.0 - self.dropout
        for i in reversed(range(len(self.layers))):
            drop_mask, relu_mask = self._caches[i]
            if relu_mask is not None:
                grad = grad * relu_mask
            need_grad = i > 0 or input_grad
            grad = self.layers[i].backward(grad, input_grad=need_grad)
            if not need_grad:
                return None
            if drop_mask is not None:
                grad = grad * drop_mask * (1.0 / keep)
        return grad

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    def train(self):
        """Training mode: dropout on, BatchNorm uses batch statistics."""
        self._set_mode(True)
        return self

    def eval(self):
        """Evaluation mode: dropout off, BatchNorm uses running statistics."""
        self._set_mode(False)
        return self

    def _set_mode(self, training):
        self.training = training
        for layer in self.layers:
            layer.training = training

    def parameters(self):
        """
        Yield ``(layer, name)`` for every learnable array.

        The array is ``layer.params[name]``, its gradient ``layer.grads[name]``.
        """
        for layer in self.layers:
            for name in layer.params:
                yield layer, name

    def predict(self, X, A):
        """Class probabilities in evaluation mode (restores the previous mode)."""
        was_training = self.training
        self.eval()
        probs = GraphUtils.softmax(self.forward(X, A))
        self._set_mode(was_training)
        return probs

    def state_dict(self):
        """Copy of all parameters and buffers, e.g. to checkpoint the best epoch."""
        return [
            {
                "params": {k: v.copy() for k, v in layer.params.items()},
                "buffers": {k: v.copy() for k, v in layer.buffers.items()},
            }
            for layer in self.layers
        ]

    def load_state_dict(self, state):
        """Restore a ``state_dict()`` in place (keeps optimizer references valid)."""
        for layer, saved in zip(self.layers, state):
            for kind in ("params", "buffers"):
                for k, v in saved[kind].items():
                    np.copyto(getattr(layer, kind)[k], v)
