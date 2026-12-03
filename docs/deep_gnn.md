# Deeper GNNs: DropEdge and PairNorm

## About

Two parameter-free techniques that make deeper message-passing networks trainable. Both are options of
every model (`GNNModel(..., drop_edge=p, norm="pairnorm")`, or `--drop-edge` / `--norm pairnorm` in
`train.py`).

## Why depth hurts: oversmoothing

Every GCN layer multiplies by $\hat{A}$, a low-pass filter whose largest eigenvalue is 1. After many layers
$\hat{A}^k H$ approaches the dominant eigenvector: all node representations of a connected component become
(proportional to) the same vector and the classes can no longer be separated. APPNP avoids it by
construction (see [`appnp.md`](appnp.md)); DropEdge and PairNorm attack it inside an ordinary deep GNN.

## DropEdge (Rong et al., 2020)

### Forward

In training mode, at **every** forward pass each undirected edge is removed independently with
probability $p$, and the operator is rebuilt from the thinned graph:

$$A_{drop} = A \odot M, \qquad M_{ij} = M_{ji} \sim \text{Bernoulli}(1 - p), \qquad P = \text{preprocess}(A_{drop})$$

(e.g. $P = \hat{A}_{drop}$ for GCN, so the degrees are re-normalised). Self-loops are kept.
In evaluation mode the full graph is used (its operator is computed once and cached).

* It slows down the convergence to the smooth subspace (fewer edges = less mixing per layer).
* It is a data augmentation: each epoch sees a different random sub-graph.
* In the terms of *Message passing all the way up* (Veličković, 2022), the theory behind this repository,
  it is message passing over a **modified graph**, one that is redrawn at every training step.

### Backward

$P$ is a constant of the forward pass: every layer caches the $P$ it used and back-propagates through it
($\partial L/\partial H = P^T G W^T$ for GCN), exactly as without DropEdge. Nothing else changes.

### Code

```python
if self.training and self.drop_edge > 0:
    P = self.preprocess(GraphUtils.drop_edges(A, self.drop_edge, self.rng))
else:
    P = self.operator(A)            # cached
```

`GraphUtils.drop_edges` samples the upper triangle and mirrors it, so the graph stays symmetric
(dense and `scipy.sparse` inputs).

## PairNorm (Zhao & Akoglu, 2020)

### Forward

Applied to the output of every hidden layer, before its ReLU:

$$C = X - \frac{1}{N}\sum_i X_i \qquad \text{(centre)}$$
$$r = \sqrt{\frac{1}{N}\sum_i \|C_i\|_2^2}, \qquad Y = s\,\frac{C}{r} \qquad \text{(rescale)}$$

After PairNorm the mean squared distance between pairs of nodes, $\frac{1}{N^2}\sum_{i,j}\|Y_i - Y_j\|^2 = 2s^2$,
is constant: the representations cannot all collapse onto one point.

### Backward

With $G = \partial L/\partial Y$ and $r^2 = \frac{1}{N}\sum_i\|C_i\|^2$ (so $\partial r / \partial C = C / (N r)$):

$$\frac{\partial L}{\partial C} = \frac{s}{r}\left(G - C\,\frac{\sum_{i,f} G_{if} C_{if}}{N r^2}\right)$$

and the centring $C = X - \text{mean}(X)$ subtracts the column mean of the gradient:

$$\frac{\partial L}{\partial X} = \frac{\partial L}{\partial C} - \frac{1}{N}\sum_i \frac{\partial L}{\partial C_i}$$

`PairNorm` lives in `core/utils.py` next to `BatchNorm1D`; both are checked against finite differences.

## Usage

```sh
python train.py --model GCN --layers 14                       # 16-layer GCN
python train.py --model GCN --layers 14 --norm pairnorm       # + PairNorm
python train.py --model GCN --layers 14 --drop-edge 0.3       # + DropEdge
python train.py --model APPNP --hidden 64                     # deep propagation, shallow network
```

## References

* Rong, Y., Huang, W., Xu, T., & Huang, J. (2020). DropEdge: Towards Deep Graph Convolutional Networks on Node Classification. ICLR.
* Zhao, L., & Akoglu, L. (2020). PairNorm: Tackling Oversmoothing in GNNs. ICLR.
* Veličković, P. (2022). Message passing all the way up. arXiv. https://arxiv.org/abs/2202.11097
