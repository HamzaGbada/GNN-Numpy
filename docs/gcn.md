# GCN Numpy

## About

This is concise implementation of Graph Convolution Network (GCN) for educational purpose using **Numpy**.

### The message-passing view

The theory behind this repository is *Message passing all the way up* (Veličković, 2022): any function of
interest over a graph can, in all likelihood, be written as pairwise message passing, just over a possibly
**modified graph**. In the code, that graph is what the model's `preprocess(A)` hook returns.
For GCN it is the input graph **plus a self-loop on every node**, with symmetric degree weights,
$\hat{A} = \tilde{D}^{-1/2}(A + I)\tilde{D}^{-1/2}$: the self-loop is how a node's own features reach its update.


## Required theory


### Step 1: Data Representation
- **Adjacency Matrix $A$**:
  - Represents the graph structure where $A_{ij} = 1$ if there is an edge between nodes $i$ and $j$, and $A_{ij} = 0$ otherwise.
- **Input Feature Matrix $X$**:
  - Represents node features where each row corresponds to a node and each column corresponds to a feature.

### Step 2: Initialization
- **Weight Matrices $W^{(l)}$**:
  - One independent matrix per layer, Glorot/Xavier uniform:
    $$W^{(l)} \sim \mathcal{U}\left(-\sqrt{\tfrac{6}{F_{in}+F_{out}}}, \sqrt{\tfrac{6}{F_{in}+F_{out}}}\right)$$
- **Bias Vectors $b^{(l)}$**:
  - Initialized to zeros.

### Step 3: Forward Propagation
- **Renormalized adjacency $\hat{A}$** (Kipf & Welling's *renormalization trick*):
  - Add self-loops and normalise symmetrically:
    $$\tilde{A} = A + I, \qquad \tilde{D}_{ii} = \sum_j \tilde{A}_{ij}, \qquad \hat{A} = \tilde{D}^{-\frac{1}{2}} \tilde{A} \tilde{D}^{-\frac{1}{2}}$$
  - $\hat{A}$ depends only on the graph, so it is computed **once** (`GCN.preprocess`) and reused by every layer and every epoch.
  - $\tilde{D}^{-1/2}$ is diagonal: scaling rows and columns by the vector $d_i^{-1/2}$ replaces any matrix inverse.
  - $\hat{A}$ is a **low-pass filter**: its eigenvalues lie in $(-1, 1]$, so propagation averages neighbouring features.
    It must not be confused with the normalised Laplacian $L = I - D^{-1/2} A D^{-1/2}$, a *high-pass*
    filter with eigenvalues in $[0, 2]$: propagating with $L$ amplifies differences between neighbours,
    and repeated application makes features grow like $2^k$.
- **Graph Convolution Operation**:
  - Compute the node representation matrix at layer $l+1$:
    $$Z^{(l)} = \hat{A} \left(H^{(l)} W^{(l)}\right) + b^{(l)}, \qquad H^{(l+1)} = \sigma\left(Z^{(l)}\right)$$
  - $\sigma$ is ReLU for hidden layers; the last layer returns the logits $Z^{(L)}$ without activation.
  - Computing $\hat{A}(HW)$ instead of $(\hat{A}H)W$ gives the same result (associativity) but propagates
    $F_{out}$ columns instead of $F_{in}$ (16 instead of 1433 on Cora).

### Step 4: Loss Calculation
- **Softmax + cross-entropy on the labelled nodes** $\mathcal{V}_L$ (semi-supervised: only training nodes count):
  $$\hat{Y} = \text{softmax}\left(Z^{(L)}\right), \qquad
  \mathcal{L} = -\frac{1}{|\mathcal{V}_L|} \sum_{i \in \mathcal{V}_L} \sum_{c=1}^{C} Y_{ic} \log \hat{Y}_{ic}$$
- The softmax and the log are fused for numerical stability (`GraphUtils.softmax_cross_entropy`).

### Step 5: Backpropagation
- **Output gradient** (softmax + cross-entropy):
  $$G^{(L)} = \frac{\partial \mathcal{L}}{\partial Z^{(L)}} = \frac{1}{|\mathcal{V}_L|}\left(\hat{Y} - Y\right) \quad \text{on labelled rows, } 0 \text{ elsewhere}$$
- **One layer** $Z = \hat{A} H W + b$, given $G = \partial \mathcal{L} / \partial Z$ (note $\hat{A}^T = \hat{A}$):
  $$\frac{\partial \mathcal{L}}{\partial W} = H^T \hat{A}^T G, \qquad
  \frac{\partial \mathcal{L}}{\partial b} = \mathbf{1}^T G, \qquad
  \frac{\partial \mathcal{L}}{\partial H} = \hat{A}^T G W^T$$
- **Through the activation** of the previous layer (chain rule, $\odot$ = element-wise product):
  $$G^{(l-1)} = \frac{\partial \mathcal{L}}{\partial H^{(l)}} \odot \mathbb{1}\left[Z^{(l-1)} > 0\right]$$
  Every hidden layer has its own $W^{(l)}$ and its own cached $H^{(l)}$, $Z^{(l)}$; the ReLU mask must be applied
  between every pair of layers.
- **Parameter Update**: gradients are computed first for *all* layers, then an optimizer applies them, e.g.
  $$W_{new} = W_{old} - \alpha \frac{\partial \mathcal{L}}{\partial W}$$
  (`core/optim.py` provides SGD and Adam.)

### Step 6: Training Loop
- **Iteration**:
  - Repeat steps 3-5 iteratively until convergence or for a fixed number of epochs.


## References

* Kipf, Thomas & Welling, Max. (2016). Semi-Supervised Classification with Graph Convolutional Networks.
* Veličković, P. (2022). Message passing all the way up. arXiv. https://arxiv.org/abs/2202.11097  


