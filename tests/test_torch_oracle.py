"""
Cross-check every analytic gradient against PyTorch autograd.

Each layer type is re-implemented here in PyTorch directly from its
equations (independently of the NumPy code), the NumPy parameters are copied
in, and autograd's gradients must equal the hand-written backward passes.
Skipped when PyTorch is not installed: the library itself never needs it.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from core import MODEL_REGISTRY, get_model  # noqa: E402
from core.APPNP_scratch.layers import APPNPPropagation  # noqa: E402
from core.GAT_scratch.layers import GATLayer  # noqa: E402
from core.GCN_scratch.layers import GCNLayer  # noqa: E402
from core.GIN_scratch.layers import GINLayer  # noqa: E402
from core.GraphSAGE_scratch.layers import GraphSAGELayer  # noqa: E402
from core.MLP_scratch.layers import LinearLayer  # noqa: E402
from core.utils import GraphUtils  # noqa: E402
from tests.test_gradients import randomize_biases  # noqa: E402

torch.set_default_dtype(torch.float64)


def t(x):
    return torch.tensor(np.asarray(x, dtype=float))


def gcn_norm(A):
    A = A + torch.diag((torch.diagonal(A) == 0).double())
    d = A.sum(1) ** -0.5
    return d[:, None] * A * d[None, :]


def torch_layer(layer, H, A, p):
    """Forward of one layer, from the paper equations. p: name -> torch tensor."""
    if isinstance(layer, GCNLayer):
        return gcn_norm(A) @ (H @ p["weight"]) + p["bias"]
    if isinstance(layer, LinearLayer):
        return H @ p["weight"] + p["bias"]
    if isinstance(layer, GraphSAGELayer):
        deg = A.sum(1, keepdim=True)
        mean = torch.where(deg > 0, A / deg.clamp(min=1e-12), torch.zeros_like(A))
        return H @ p["W_self"] + mean @ H @ p["W_neigh"] + p["bias"]
    if isinstance(layer, GINLayer):
        eps = p["eps"] if "eps" in p else t(layer.eps)
        S = (1 + eps) * H + (A - torch.diag(torch.diagonal(A))) @ H
        Z = S @ p["W1"] + p["b1"]
        Z = (Z - Z.mean(0)) / torch.sqrt(Z.var(0, unbiased=False) + layer.bn.eps) * p["gamma"] + p["beta"]
        return torch.relu(Z) @ p["W2"] + p["b2"]
    if isinstance(layer, GATLayer):
        K, F = layer.heads, layer.F_out
        mask = (A + torch.eye(A.shape[0])) != 0
        Z = (H @ p["W"]).reshape(-1, K, F)
        outs = []
        for h in range(K):
            s_l = Z[:, h] @ p["a"][:F, h]
            s_r = Z[:, h] @ p["a"][F:, h]
            e = torch.nn.functional.leaky_relu(s_l[:, None] + s_r[None, :], layer.alpha)
            att = torch.softmax(e.masked_fill(~mask, float("-inf")), dim=1)
            outs.append(att @ Z[:, h])
        out = torch.cat(outs, dim=1) if layer.concat else torch.stack(outs).mean(0)
        return out + p["bias"]
    if isinstance(layer, APPNPPropagation):
        P, Zk = gcn_norm(A), H
        for _ in range(layer.K):
            Zk = (1 - layer.alpha) * P @ Zk + layer.alpha * H
        return Zk
    raise TypeError(type(layer))


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
@pytest.mark.parametrize("hidden_layers", [0, 2])
def test_gradients_match_autograd(name, hidden_layers, graph):
    X, A, y = graph
    mask = np.arange(X.shape[0]) % 3 != 0
    kwargs = {"heads": 2, "out_heads": 2} if name == "GAT" else {}
    model = get_model(name, X.shape[1], 4, y.shape[1], layers=hidden_layers, seed=0, **kwargs)
    randomize_biases(model)

    # NumPy: forward + hand-written backward
    _, g = GraphUtils.softmax_cross_entropy(model.forward(X, A), y, mask)
    dX = model.backward(g, input_grad=True)

    # PyTorch: same parameters, autograd
    params = [{k: t(v).requires_grad_() for k, v in layer.params.items()} for layer in model.layers]
    H = Xt = t(X).requires_grad_()
    At = t(A)
    for i, (layer, p) in enumerate(zip(model.layers, params)):
        H = torch_layer(layer, H, At, p)
        if model.uses_activation(i):
            H = torch.relu(H)
    loss = torch.nn.functional.cross_entropy(H[t(mask).bool()], t(y.argmax(1)).long()[t(mask).bool()])
    loss.backward()

    for layer, p in zip(model.layers, params):
        for k, v in p.items():
            np.testing.assert_allclose(layer.grads[k], v.grad.numpy(), rtol=1e-7, atol=1e-12,
                                       err_msg=f"{name}: {type(layer).__name__}.{k}")
    np.testing.assert_allclose(dX, Xt.grad.numpy(), rtol=1e-7, atol=1e-12)
