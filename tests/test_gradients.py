"""
Finite-difference gradient checks.

Every analytic gradient (parameters and inputs, every layer and every model
depth) must match central differences. backward() must not change parameters.
"""

import numpy as np
import pytest

from core import MODEL_REGISTRY
from core.APPNP_scratch.layers import APPNPPropagation
from core.GAT_scratch.layers import GATLayer
from core.GCN_scratch.layers import GCNLayer
from core.GIN_scratch.layers import GINLayer
from core.GraphSAGE_scratch.layers import GraphSAGELayer
from core.MLP_scratch.layers import LinearLayer
from core.utils import BatchNorm1D, GraphUtils
from tests.gradcheck import grads_match, numerical_grad, rel_error

MODELS = sorted(MODEL_REGISTRY)

# factories (in_feat, out_feat, rng) -> layer
LAYERS = {
    "GCN": GCNLayer,
    "GAT": GATLayer,
    "GIN": GINLayer,
    "GraphSAGE": GraphSAGELayer,
    "MLP": LinearLayer,
    "APPNP": lambda i, o, rng: APPNPPropagation(K=4, alpha=0.2),  # no params, maps i -> i
}


def randomize_biases(model, seed=0):
    """Move zero-initialised biases off 0, so no ReLU input sits exactly on its kink."""
    rng = np.random.default_rng(seed)
    for layer in model.layers:
        for name, p in layer.params.items():
            if name in ("bias", "b1", "b2", "beta"):
                p += rng.normal(scale=0.1, size=p.shape)


@pytest.mark.parametrize("name", MODELS)
def test_layer_gradients(name, graph):
    """Single layer, loss = sum(out * R) for a fixed random R."""
    X, A, _ = graph
    X = X.copy()
    rng = np.random.default_rng(0)
    model = MODEL_REGISTRY[name](X.shape[1], 5, 2, layers=0, seed=0)
    P = model.preprocess(A)
    layer = LAYERS[name](X.shape[1], 5, rng=rng)
    R = rng.normal(size=layer.forward(X, P).shape)

    def loss():
        return float(np.sum(layer.forward(X, P) * R))

    loss()
    dX = layer.backward(R)

    for pname, p in layer.params.items():
        num = numerical_grad(loss, p)
        assert grads_match(layer.grads[pname], num), f"{name}.{pname}"
    assert grads_match(dX, numerical_grad(loss, X)), f"{name} dX"


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("hidden_layers", [0, 1, 2])
def test_model_gradients(name, hidden_layers, graph):
    """Full model + masked softmax cross-entropy, every parameter of every layer."""
    X, A, y = graph
    X = X.copy()
    mask = np.zeros(X.shape[0], dtype=bool)
    mask[::2] = True
    model = MODEL_REGISTRY[name](X.shape[1], 5, y.shape[1], layers=hidden_layers, seed=1)
    randomize_biases(model)

    def loss():
        return GraphUtils.softmax_cross_entropy(model.forward(X, A), y, mask)[0]

    _, grad_logits = GraphUtils.softmax_cross_entropy(model.forward(X, A), y, mask)
    dX = model.backward(grad_logits, input_grad=True)

    for i, (layer, pname) in enumerate(model.parameters()):
        num = numerical_grad(loss, layer.params[pname])
        err = rel_error(layer.grads[pname], num)
        assert grads_match(layer.grads[pname], num), f"{name} param #{i} '{pname}': rel_err={err:.2e}"
    assert grads_match(dX, numerical_grad(loss, X)), f"{name} dX"


@pytest.mark.parametrize("name", MODELS)
def test_gradients_with_dropout(name, graph):
    """With a fixed dropout mask, backward must still be the exact gradient."""
    X, A, y = graph
    model = MODEL_REGISTRY[name](X.shape[1], 5, y.shape[1], layers=1, dropout=0.5, seed=3)
    randomize_biases(model)
    state = model.rng.bit_generator.state

    def loss():
        model.rng.bit_generator.state = state  # replay the same dropout masks
        return GraphUtils.softmax_cross_entropy(model.forward(X, A), y)[0]

    model.rng.bit_generator.state = state
    _, g = GraphUtils.softmax_cross_entropy(model.forward(X, A), y)
    model.backward(g)
    for layer, pname in model.parameters():
        num = numerical_grad(loss, layer.params[pname])
        assert grads_match(layer.grads[pname], num), f"{name}.{pname}"


def test_batchnorm_gradients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(7, 4))
    R = rng.normal(size=(7, 4))
    bn = BatchNorm1D(4)
    bn.gamma[:] = rng.normal(size=(1, 4))
    bn.beta[:] = rng.normal(size=(1, 4))

    def loss():
        return float(np.sum(bn.forward(X) * R))

    loss()
    dX = bn.backward(R)
    assert grads_match(dX, numerical_grad(loss, X))
    assert grads_match(bn.grads["gamma"], numerical_grad(loss, bn.gamma))
    assert grads_match(bn.grads["beta"], numerical_grad(loss, bn.beta))


@pytest.mark.parametrize("name", MODELS)
def test_backward_does_not_update_parameters(name, graph):
    X, A, y = graph
    model = MODEL_REGISTRY[name](X.shape[1], 5, y.shape[1], layers=1, seed=0)
    before = model.state_dict()
    _, g = GraphUtils.softmax_cross_entropy(model.forward(X, A), y)
    model.backward(g)
    after = model.state_dict()
    for b, a in zip(before, after):
        for k in b["params"]:
            np.testing.assert_array_equal(b["params"][k], a["params"][k])
