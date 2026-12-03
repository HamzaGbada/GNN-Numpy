# Changelog

## v0.2.0 — first release

Educational Graph Neural Networks in pure NumPy, built on one Message-Passing (MPNN) template:
every model is a `GNNModel` and every layer an `MPNNLayer` (message → aggregate → update), with
hand-written backward passes checked against finite differences and PyTorch autograd.

The theory behind the repository is [*Message passing all the way up*](https://arxiv.org/abs/2202.11097)
(Veličković, 2022), of which this is an unofficial implementation: every model, from the MLP to APPNP, is
pairwise message passing over a possibly modified graph (`preprocess(A)`).

### Models

| Model | Paper | Cora (public split, 10 seeds) |
|---|---|---|
| MLP | baseline, no graph | 57.5 ± 1.0 |
| GCN | Kipf & Welling, 2017 | 82.1 ± 0.5 |
| GAT (multi-head, attention dropout) | Veličković et al., 2018 | 82.8 ± 0.6 |
| GraphSAGE (mean) | Hamilton et al., 2017 | 81.1 ± 0.7 |
| GIN (learnable ε, BatchNorm) | Xu et al., 2019 | 60.2 ± 3.0 |
| APPNP | Klicpera et al., 2019 | 83.5 ± 0.4 |

### Highlights

* **Correct gradients** — every layer and model is checked against finite differences, and against
  PyTorch autograd when torch is installed (`tests/test_torch_oracle.py`). Gradients are computed by
  `backward()` and applied by an optimizer (`SGD`, `Adam`, weight decay on weights only).
* **Training pipeline** — Planetoid loader (Cora, CiteSeer, PubMed; public split, identical to PyG,
  safe restricted unpickler), `Trainer` with early stopping and best-model restore, `train.py` CLI
  with multi-seed runs and learning-curve plots.
* **Fast and sparse** — `scipy.sparse` operators by default and edge-list GAT: one training step on
  Cora takes 5–35 ms instead of 0.25–16 s. Dense matrices still work and give the same results.
* **Deeper GNNs** — DropEdge and PairNorm on every model (`--drop-edge`, `--norm pairnorm`).
* **Graph classification** — block-diagonal `GraphBatch`, sum/mean readout and
  `examples/graph_classification.py`, which reproduces the expressiveness argument of `docs/wl.md`
  (sum aggregation separates regular graphs, mean does not; no model passes the 1-WL limit).
* **Docs** — one theory + backpropagation page per model in `docs/`, each tied to the message-passing view
  of Veličković (2022) (`docs/mpnn.md`).
* **Packaging and CI** — `pip install .` (Python ≥ 3.10, NumPy ≥ 1.26), tests on Python 3.10–3.13
  in GitHub Actions; torch is no longer a dependency.

### Fixed (compared with the original implementation)

* GCN used the high-pass $I - D^{-1/2}AD^{-1/2}$ instead of the renormalised low-pass
  $\tilde{D}^{-1/2}(A + I)\tilde{D}^{-1/2}$ (Cora accuracy 23% → 82%), and inverted it at every forward pass.
* GCN and GraphSAGE reused one hidden-layer object for all hidden layers, and ReLU derivatives were
  missing in backward; GraphSAGE applied ReLU to the output logits.
* GIN updated ε before using it to compute the input gradient; GAT fed logits into a loss that expected
  probabilities.
* Parameters were updated inside `backward()`; dropout and BatchNorm ignored training / evaluation mode.
* `pip install` missed the model sub-packages; the README had a stale clone URL and claims the code did
  not support.
