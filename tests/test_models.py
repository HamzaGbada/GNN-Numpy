import numpy as np
import pytest

from core import MODEL_REGISTRY, get_model
from core.optim import SGD, Adam
from core.utils import GraphUtils

MODELS = sorted(MODEL_REGISTRY)


def fit(model, X, A, y, optimizer, epochs):
    losses = []
    for _ in range(epochs):
        loss, grad = GraphUtils.softmax_cross_entropy(model.forward(X, A), y)
        model.backward(grad)
        optimizer.step()
        losses.append(loss)
    return losses


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("hidden_layers", [0, 1, 3])
def test_output_shape_and_independent_layers(name, hidden_layers, graph):
    X, A, y = graph
    model = get_model(name, X.shape[1], 6, y.shape[1], layers=hidden_layers, seed=0)
    logits = model.forward(X, A)
    assert logits.shape == y.shape
    assert len(model.layers) >= hidden_layers + 2
    assert len({id(layer) for layer in model.layers}) == len(model.layers)


@pytest.mark.parametrize("name", MODELS)
def test_logits_can_be_negative(name, graph):
    """The last layer has no activation (GraphSAGE used to apply ReLU there)."""
    X, A, y = graph
    logits = get_model(name, X.shape[1], 6, y.shape[1], layers=0, seed=0).forward(X, A)
    assert (logits < 0).any()


@pytest.mark.parametrize("name", MODELS)
def test_seed_makes_models_reproducible(name, graph):
    X, A, y = graph
    a = get_model(name, X.shape[1], 6, y.shape[1], seed=7).forward(X, A)
    b = get_model(name, X.shape[1], 6, y.shape[1], seed=7).forward(X, A)
    c = get_model(name, X.shape[1], 6, y.shape[1], seed=8).forward(X, A)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("opt", [SGD, Adam])
def test_training_reduces_loss(name, opt, graph):
    X, A, y = graph
    model = get_model(name, X.shape[1], 8, y.shape[1], layers=1, seed=0)
    lr = 0.05 if opt is Adam else 0.5
    losses = fit(model, X, A, y, opt(model, lr=lr), epochs=200)
    assert np.all(np.isfinite(losses))
    # random labels on a tiny graph: smoothing models (GCN, GAT) learn slowly
    assert losses[-1] < 0.85 * losses[0]


@pytest.mark.parametrize("name", MODELS)
def test_eval_mode_is_deterministic(name, graph):
    """Dropout is off and BatchNorm uses running stats in eval mode."""
    X, A, y = graph
    model = get_model(name, X.shape[1], 6, y.shape[1], dropout=0.5, seed=0)
    model.forward(X, A)  # one training pass (updates BatchNorm running stats)
    model.eval()
    np.testing.assert_array_equal(model.forward(X, A), model.forward(X, A))
    model.train()
    assert not np.allclose(model.forward(X, A), model.forward(X, A))


def test_predict_returns_probabilities_and_keeps_mode(graph):
    X, A, y = graph
    model = get_model("GCN", X.shape[1], 6, y.shape[1], dropout=0.5, seed=0)
    probs = model.predict(X, A)
    np.testing.assert_allclose(probs.sum(1), 1.0)
    assert model.training


@pytest.mark.parametrize("name", MODELS)
def test_state_dict_roundtrip(name, graph):
    X, A, y = graph
    model = get_model(name, X.shape[1], 6, y.shape[1], seed=0).eval()
    out = model.forward(X, A)
    state = model.state_dict()
    model.train()
    fit(model, X, A, y, Adam(model, lr=0.1), epochs=5)
    model.eval()
    assert not np.allclose(model.forward(X, A), out)
    model.load_state_dict(state)
    np.testing.assert_allclose(model.forward(X, A), out)


def test_operator_is_computed_once(graph, monkeypatch):
    X, A, y = graph
    model = get_model("GCN", X.shape[1], 6, y.shape[1], seed=0)
    calls = []
    original = model.preprocess
    monkeypatch.setattr(model, "preprocess", lambda A: calls.append(1) or original(A))
    for _ in range(3):
        model.forward(X, A)
    assert len(calls) == 1
    model.forward(X, A.copy())  # a different graph object -> recomputed
    assert len(calls) == 2


def test_gin_eps_is_learned(graph):
    X, A, y = graph
    model = get_model("GIN", X.shape[1], 6, y.shape[1], seed=0)
    fit(model, X, A, y, SGD(model, lr=0.1), epochs=3)
    assert any(layer.eps[0] != 0.0 for layer in model.layers)


def test_weight_decay_only_on_weights(graph):
    X, A, y = graph
    model = get_model("GCN", X.shape[1], 6, y.shape[1], seed=0)
    for layer in model.layers:
        layer.grads = {k: np.zeros_like(v) for k, v in layer.params.items()}
        layer.bias += 1.0
    before = model.state_dict()
    SGD(model, lr=0.1, weight_decay=0.5).step()
    for layer, saved in zip(model.layers, before):
        np.testing.assert_allclose(layer.weight, saved["params"]["weight"] * (1 - 0.05))
        np.testing.assert_array_equal(layer.bias, saved["params"]["bias"])


def test_adam_matches_reference_update():
    """One Adam step moves each parameter by -lr * sign(g) (bias-corrected)."""

    class Dummy:
        def __init__(self):
            self.params = {"w": np.array([1.0, -2.0, 3.0])}
            self.grads = {"w": np.array([0.5, -4.0, 0.0])}
            self.decay = set()

    class M:
        layers = [Dummy()]

        def parameters(self):
            yield self.layers[0], "w"

    m = M()
    Adam(m, lr=0.1).step()
    np.testing.assert_allclose(m.layers[0].params["w"], [0.9, -1.9, 3.0], atol=1e-6)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        get_model("GCN", 4, 4, 2, layers=-1)
    with pytest.raises(ValueError):
        get_model("GCN", 4, 4, 2, dropout=1.0)
    with pytest.raises(KeyError):
        get_model("Transformer", 4, 4, 2)
