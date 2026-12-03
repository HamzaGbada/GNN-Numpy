# APPNP Numpy

## About

This is concise implementation of APPNP ("Predict then Propagate", Klicpera et al., 2019) for educational
purpose using **Numpy**, together with the MLP baseline it is built from.

### The message-passing view

The theory behind this repository is *Message passing all the way up* (Veličković, 2022): any function of
interest over a graph can, in all likelihood, be written as pairwise message passing, just over a possibly
**modified graph**. In the code, that graph is what the model's `preprocess(A)` hook returns.
Two extreme cases live here. The MLP passes messages over the **empty graph** (`preprocess` returns
`None`: no edges, only the node's own features). APPNP's propagation passes messages $K$ times over the
GCN graph $\hat{A}$, and the teleport term $\alpha H$ is a message from each node's own prediction.


## Idea

A GCN layer mixes two things: a learned transformation ($HW$) and one step of propagation ($\hat{A}\,\cdot$).
Stacking more layers to see further in the graph therefore also adds weights, and every extra
propagation step pulls node representations towards the same vector (oversmoothing).

APPNP **decouples** them:

1. **Predict** — a plain MLP computes a prediction for every node from its own features only.
2. **Propagate** — the predictions are smoothed over the graph with personalized PageRank,
   a propagation with **no learnable parameters** and a *teleport* back to each node's own prediction.

## Required theory

### Step 1: Prediction (MLP)

$$H = \text{MLP}(X) = \text{ReLU}(X W^{(1)} + b^{(1)})\, W^{(2)} + b^{(2)}$$

The MLP is a stack of `LinearLayer`s (`core/MLP_scratch/`). In MPNN terms a linear layer is a layer with an
**empty neighbourhood**: message $= HW$, aggregation $=$ nothing, update $= +\,b$. On its own it is the
`MLP` baseline model, which shows how much accuracy the graph structure adds.

### Step 2: Propagation (personalized PageRank)

With the GCN operator $\hat{A} = \tilde{D}^{-1/2}(A + I)\tilde{D}^{-1/2}$ and teleport probability $\alpha$:

$$Z^{(0)} = H, \qquad Z^{(k+1)} = (1 - \alpha)\, \hat{A} Z^{(k)} + \alpha H, \qquad k = 0, \dots, K-1$$

* $(1-\alpha)\hat{A}Z^{(k)}$ — one step of diffusion over the graph;
* $\alpha H$ — the teleport term: with probability $\alpha$ the random walk restarts at the node itself, so
  every node stays anchored to its own prediction and $K$ can be large (10 or more) without oversmoothing.

As $K \to \infty$ this power iteration converges to the personalized-PageRank solution

$$Z = \alpha \left(I - (1-\alpha)\hat{A}\right)^{-1} H$$

(checked in `tests/test_extensions.py`). The iteration avoids the $O(N^3)$ inverse and only uses
$\hat{A} @ Z$, so it also works with sparse matrices.

The logits are $Z$; softmax and cross-entropy are applied in the loss.

### Step 3: Backpropagation

* **Propagation** (`APPNPPropagation.backward`). Unrolling the $K$ steps in reverse with $G = \partial L/\partial Z^{(K)}$:

  $$\text{for } k = K, \dots, 1: \quad \frac{\partial L}{\partial H} \mathrel{+}= \alpha G, \qquad G \leftarrow (1-\alpha)\,\hat{A}^T G$$
  $$\text{finally:} \quad \frac{\partial L}{\partial H} \mathrel{+}= G \qquad (\text{because } Z^{(0)} = H)$$

  The propagation has no parameters, so only $\partial L/\partial H$ is returned.

* **MLP** (`LinearLayer.backward`), for $Y = HW + b$ and $G = \partial L/\partial Y$:

  $$\frac{\partial L}{\partial W} = H^T G, \qquad \frac{\partial L}{\partial b} = \mathbf{1}^T G, \qquad \frac{\partial L}{\partial H} = G W^T$$

  and between the linear layers the ReLU mask $\mathbb{1}[\cdot > 0]$.

### Step 4: How it fits the template

`APPNP` is a `GNNModel` whose layer list is `[Linear, (Linear) x layers, Linear, APPNPPropagation]`.
Two hooks tell the shared forward/backward loop where ReLU and dropout go:

```python
def uses_dropout(self, i):     # dropout inside the MLP, not on the propagation input
    return i < len(self.layers) - 1

def uses_activation(self, i):  # no ReLU on the MLP output nor after propagation
    return i < len(self.layers) - 2
```

## Usage

Note on weight decay: the paper uses $\lambda = 5\cdot10^{-3}$ on the **first** layer only. The optimizer here
applies weight decay to every weight matrix, and at that strength shrinking the output layer as well collapses
the logits (≈57% on Cora, MLP level); keep the default $5\cdot10^{-4}$.

```sh
python train.py --model APPNP --hidden 64 --K 10 --alpha 0.1
python train.py --model MLP        # no graph: the baseline
```

## References

* Klicpera, J., Bojchevski, A., & Günnemann, S. (2019). Predict then Propagate: Graph Neural Networks meet Personalized PageRank. ICLR.
* Veličković, P. (2022). Message passing all the way up. arXiv. https://arxiv.org/abs/2202.11097
