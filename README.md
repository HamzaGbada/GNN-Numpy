# GNN from Scratch with NumPy

**GCN · GAT · GIN · GraphSAGE · APPNP · MPNN**

This project provides **clean, educational, NumPy-only implementations** of major **Graph Neural Network (GNN)** architectures, implemented **from scratch** to expose their mathematical foundations.

> **Unofficial implementation** of the ideas in [*Message passing all the way up*](https://arxiv.org/abs/2202.11097)
> (Veličković, 2022): every model here, from GCN and GAT to an MLP and APPNP, is written as pairwise message
> passing on one shared `message → aggregate → update` template.


## Philosophy

The goal is **not performance**, but **understanding**:

- **NumPy only** — No PyTorch/PyG/DGL for modeling
- **Explicit matrix operations** — Every computation is visible
- **Manual backpropagation** — Gradients computed by hand
- **Theory–code alignment** — Mathematical equations map directly to implementation
- **Unified MPNN view** — All GNNs expressed through the same framework

This repository is designed for **learning, teaching, and self-study**. Each GNN is implemented as a specialization of the **Message Passing Neural Network (MPNN)** framework using the **Template Method design pattern**.


## Implemented Models

| Model | Description |
|-------|-------------|
| **GCN** | Graph Convolutional Network |
| **GAT** | Graph Attention Network |
| **GIN** | Graph Isomorphism Network |
| **GraphSAGE** | Sample & Aggregate |
| **APPNP** | Predict then Propagate (MLP + personalized PageRank) |
| **MLP** | Baseline that ignores the graph |
| **MPNN** | Message Passing Neural Network (general framework) |

All models are trained and evaluated on **node classification tasks** (Cora, CiteSeer, PubMed), and any of
them can be turned into a **graph classifier** with a sum/mean readout (see
[`examples/graph_classification.py`](examples/graph_classification.py)). Every model also accepts
**DropEdge** and **PairNorm** for deeper networks.


## From MPNN Theory to Software Architecture

All modern GNNs can be expressed as instances of the **MPNN framework** (Gilmer et al., 2017); Veličković (2022) argues
that even models usually described as going "beyond message passing" are message passing over a modified graph. This unifying perspective reveals that different GNN architectures are simply different choices for three core operations.

### General MPNN Layer

For each node $i$ at layer $l$:

**1. Message** — Compute messages from neighbors
$$m_{ij}^{(l)} = M^{(l)}(h_i^{(l)}, h_j^{(l)}, e_{ij})$$

**2. Aggregation** — Combine neighbor messages
$$m_i^{(l)} = \bigoplus_{j \in \mathcal{N}(i)} m_{ij}^{(l)}$$

**3. Update** — Compute new node representation
$$h_i^{(l+1)} = U^{(l)}(h_i^{(l)}, m_i^{(l)})$$

Each GNN architecture defines its own:
- **Message function** $M$ — How to construct messages
- **Aggregation operator** $\bigoplus$ — How to combine messages  
- **Update function** $U$ — How to update node states

```mermaid
flowchart TD
    subgraph Neighbor_Messages
        J1[h_j1]
        J2[h_j2]
        J3[h_j3]
    end
    I[h_i] --> M[Compute messages]
    J1 --> M
    J2 --> M
    J3 --> M
    M --> A[Aggregate messages]
    A --> U[Update node state]
```


## Template Method Design Pattern

This project implements MPNN using the **Template Method pattern** — a behavioral design pattern where:

- A **base class** defines the skeleton of an algorithm (`forward()`)
- **Subclasses** override specific steps without changing the overall structure

### Why Template Method for MPNN?

The Template Method is the *correct* design pattern for MPNN because:

1. **Fixed execution pipeline** — Message → Aggregate → Update is always preserved
2. **Mathematical correctness** — The MPNN equations define a fixed structure
3. **Controlled extensibility** — New GNNs only override what's mathematically different
4. **Clean separation** — Base class handles orchestration; subclasses handle specialization

### MPNN → Template Method Mapping

| MPNN Concept | Design Pattern Role | Implementation |
|--------------|---------------------|----------------|
| **Message** | Hook method | `message(X, A)` |
| **Aggregate** | Hook method | `aggregate(messages, A)` |
| **Update** | Hook method | `update(aggregated)` |
| **Forward pass** | Template method | `forward(X, A)` — fixed in base class |
| **Backward pass** | Abstract method | `backward(grad_out)` — fills `layer.grads`, returns $\partial L/\partial X$ |

```mermaid
flowchart TD
    F["forward(): Template Method"] --> MSG["message(h_i, h_j, e_ij)"]
    MSG --> AGG["aggregate(messages from neighbors)"]
    AGG --> UPD["update(node state h_i^(l+1))"]
    UPD --> NEXT{Next layer or output}
    style F fill:#f9f,stroke:#333,stroke-width:2px
    style UPD fill:#bbf,stroke:#333,stroke-width:2px
```

### Base Class: `MPNNLayer`

The abstract base class in `core/MPNN_scratch/base.py` defines:

```
forward(X, A):
    messages = message(X, A)      # Hook: subclass defines
    aggregated = aggregate(messages, A)  # Hook: subclass defines
    output = update(aggregated)   # Hook: subclass defines
    return output
```

Each GNN layer inherits from `MPNNLayer` and overrides only the methods that differ mathematically.

### Base Class: `GNNModel`

The same pattern is applied one level up. `GNNModel` (also in `core/MPNN_scratch/base.py`) owns the
**stack of layers** and fixes the layer loop once for every architecture:

```
forward(X, A):
    P = preprocess(A)                 # Hook: graph operator, computed once per graph and cached
                                      #       (rebuilt from a thinned graph each pass with DropEdge)
    for each layer l:
        H = dropout(H)                # training mode only, if uses_dropout(l)
        H = layer.forward(H, P)
        if uses_activation(l):        # Hook: default = every layer except the last -> raw logits
            H = ReLU(PairNorm(H))     # PairNorm optional

backward(dL/dlogits):                 # exact reverse of forward
    for each layer l, last to first:
        grad = PairNorm'(grad * relu_mask_l)
        grad = layer.backward(grad)   # fills layer.grads, never touches parameters
        grad = grad * dropout_mask_l
```

Models that are not a plain stack override the hooks: APPNP puts a parameter-free propagation layer after
an MLP and switches ReLU/dropout off around it; multi-head GAT overrides `build_layers` because concatenated
heads change the layer widths.

A concrete model only says which layer to build and how to pre-process the graph:

```python
class GCN(GNNModel):
    def build_layer(self, in_feat, out_feat):
        return GCNLayer(in_feat, out_feat, rng=self.rng)

    def preprocess(self, A):
        return GraphUtils.gcn_norm(A)   # D~^-1/2 (A + I) D~^-1/2
```

### Gradients vs. updates

`backward()` only **computes** gradients ($\partial L/\partial\theta$ is stored in `layer.grads`);
an **optimizer** (`core/optim.py`: `SGD`, `Adam`) applies them. Keeping the two apart means:

- the gradients are exactly the derivatives of the loss, so they are verified against finite differences in `tests/`;
- a parameter can never be updated before it is used in the chain rule;
- optimizers and weight decay are swappable without touching any layer.


## GNN → MPNN Specialization

Each implemented GNN is a **specialization** of the MPNN base layer, differing only in how `message()`, `aggregate()`, and `update()` are implemented.

```mermaid
flowchart TD
    MPNN["MPNN Layer: forward()"] --> GCN["GCN: message = XW, aggregate = Â·M"]
    MPNN --> GAT["GAT: message = attention scores, aggregate = softmax-weighted sum"]
    MPNN --> GIN["GIN: aggregate = sum, update = MLP((1+ε)h + m)"]
    MPNN --> GraphSAGE["GraphSAGE: aggregate = neighbour mean, update = self + neighbours"]
```

### Complete Mapping Table

| Model | Message | Aggregate | Update | Specialization Focus | Reference |
|-------|---------|-----------|--------|---------------------|-----------|
| **GCN** | Projection $W h_j$ | Renormalized adjacency $\hat{A} \cdot M$ | Bias | Aggregation-centric | [`docs/gcn.md`](docs/gcn.md) |
| **GAT** | Attention-weighted $\alpha_{ij} W h_j$ | Weighted sum via softmax | Bias | Message + Aggregation | [`docs/gat.md`](docs/gat.md) |
| **GIN** | Identity | Sum (injective) $\sum_{j} h_j$ | MLP with $(1+\varepsilon)$ | Update-centric | [`docs/gin.md`](docs/gin.md) |
| **GraphSAGE** | Projection $W_{neigh} h_j$ | Mean $D^{-1} A M$ | Self term $h_i W_{self}$ + bias | Aggregation-centric | [`docs/GraphSAGE.md`](docs/GraphSAGE.md) |
| **APPNP** | MLP prediction $h_j$ | $K$ steps of $(1-\alpha)\hat{A}Z + \alpha H$ | Identity | Propagation-centric (no weights) | [`docs/appnp.md`](docs/appnp.md) |
| **MLP** | Projection $W h_i$ | None (empty neighbourhood) | Bias | Baseline | [`docs/appnp.md`](docs/appnp.md) |


## Detailed GNN Equations as MPNN

### GCN as MPNN

**Mathematical formulation:**
$$h_i^{(l+1)} = \sigma\left(\sum_{j \in \mathcal{N}(i) \cup \{i\}} \frac{1}{\sqrt{d_i d_j}} W h_j^{(l)}\right)$$

**MPNN decomposition:**
- **Message**: $m_{j} = W h_j$ (linear projection, i.e. $M = HW$)
- **Aggregate**: $m_i = \sum_j \hat{A}_{ij} m_j$ with the renormalized adjacency $\hat{A} = \tilde{D}^{-1/2}(A + I)\tilde{D}^{-1/2}$, $\tilde{D}_{ii} = \sum_j (A+I)_{ij}$
- **Update**: $h_i^{(l+1)} = m_i + b$ (the model then applies $\sigma$)

Projecting before aggregating computes $\hat{A}(HW)$ rather than $(\hat{A}H)W$ — identical by associativity, but far cheaper when the input is wide (1433 → 16 on Cora).

➡ GCN uses **fixed, non-learnable aggregation** based on graph structure. $\hat{A}$ is a *low-pass* filter (spectrum in $(-1, 1]$); it is **not** the graph Laplacian $I - D^{-1/2}AD^{-1/2}$, which is a high-pass filter.


### GAT as MPNN

**Mathematical formulation:**
$$h_i^{(l+1)} = \sigma\left(\sum_{j \in \mathcal{N}(i) \cup \{i\}} \alpha_{ij} W h_j^{(l)}\right)$$

(self-loops are added in `GAT.preprocess`, so each node also attends to itself), where attention coefficients are:
$$\alpha_{ij} = \text{softmax}_j\left(\text{LeakyReLU}(a^T [Wh_i \| Wh_j])\right)$$

**MPNN decomposition:**
- **Message**: Compute attention scores $e_{ij}$ via learned attention mechanism
- **Aggregate**: Apply masked softmax and attention-weighted aggregation
- **Update**: $h_i^{(l+1)} = \sum_j \alpha_{ij} \cdot (W h_j) + b$

➡ GAT **learns edge importance dynamically** through attention.

Splitting $a = [a_l \| a_r]$ gives $a^T[Wh_i \| Wh_j] = (Wh_i)\cdot a_l + (Wh_j)\cdot a_r$, so two matrix–vector
products score **every edge at once**. The implementation works on an edge list (`core/graph.py`):
one score per edge, a softmax over each node's incoming edges, and a weighted sum — $O(E\,F)$ work with no
Python loops and no $N \times N$ matrix.


### GIN as MPNN

**Mathematical formulation:**
$$h_i^{(l+1)} = \text{MLP}\left((1 + \varepsilon) \cdot h_i^{(l)} + \sum_{j \in \mathcal{N}(i)} h_j^{(l)}\right)$$

**MPNN decomposition:**
- **Message**: $m_{ij} = h_j$ (identity)
- **Aggregate**: $m_i = \sum_j h_j$ (sum — provably injective)
- **Update**: $h_i^{(l+1)} = \text{MLP}((1+\varepsilon) h_i + m_i)$

➡ GIN is **as powerful as the Weisfeiler–Lehman graph isomorphism test**.


### GraphSAGE as MPNN

**Mathematical formulation:**
$$h_i^{(l+1)} = \sigma\left(W \cdot \text{CONCAT}(h_i^{(l)}, \text{AGG}(\{h_j : j \in \mathcal{N}(i)\}))\right)$$

**MPNN decomposition:**
- **Message**: $m_{j} = W_{neigh} h_j$ (projection; the mean is linear so this equals projecting the mean)
- **Aggregate**: $m_i = \frac{1}{|\mathcal{N}(i)|} \sum_j m_j$ (mean aggregation, $D^{-1}A$)
- **Update**: $h_i^{(l+1)} = h_i W_{self} + m_i + b$ (the model then applies $\sigma$, except on the output layer)

➡ GraphSAGE is **inductive** — can generalize to unseen nodes.


### APPNP as MPNN

**Mathematical formulation:**
$$H = \text{MLP}(X), \qquad Z^{(0)} = H, \qquad Z^{(k+1)} = (1-\alpha)\,\hat{A} Z^{(k)} + \alpha H$$

**MPNN decomposition:** an MLP (linear layers = MPNN layers with an empty neighbourhood), then one
parameter-free propagation layer:
- **Message**: the MLP prediction $h_j$
- **Aggregate**: $K$ personalized-PageRank steps; the teleport $\alpha H$ anchors each node to its own prediction
- **Update**: identity

➡ APPNP **decouples depth of propagation from depth of the network**, so it can look $K = 10$ hops away
without oversmoothing.


## Multi-Node Message Passing

The power of GNNs comes from simultaneous message passing across all nodes:

```mermaid
flowchart LR
    H1["h_1^(l)"]
    H2["h_2^(l)"]
    H3["h_3^(l)"]
    subgraph Messages
        H1 --> M1[Compute messages]
        H2 --> M1
        H3 --> M1
    end
    M1 --> AGG[Aggregate messages]
    AGG --> U["Update nodes: h_1^(l+1), h_2^(l+1), h_3^(l+1)"]
```

In matrix form, all node updates happen in parallel through matrix multiplications — this is why the NumPy implementations are vectorized.


## Design–Math Alignment

This implementation is **not a framework** — it mirrors the **mathematical definition directly**:

- Each GNN differs only in:
  - How messages are computed (`message()`)
  - How neighbors are aggregated (`aggregate()`)
  - How node states are updated (`update()`)

- The code structure follows **Gilmer et al. (2017)** exactly:
  - `forward()` implements the MPNN pipeline
  - Subclasses only override mathematically different components
  - Manual backpropagation ensures gradient correctness

This tight alignment between math and code makes the implementations ideal for:
- **Learning** — See exactly how equations become code
- **Teaching** — Use as lab exercises or lecture material
- **Research** — Modify components while preserving correctness


## Project Structure

```text
.
├── core/
│   ├── GCN_scratch/         # GCN layer + model
│   ├── GAT_scratch/         # GAT layer + model
│   ├── GIN_scratch/         # GIN layer + model
│   ├── GraphSAGE_scratch/   # GraphSAGE layer + model
│   ├── APPNP_scratch/       # Personalized-PageRank propagation + APPNP model
│   ├── MLP_scratch/         # Linear layer + MLP baseline
│   ├── MPNN_scratch/        # MPNNLayer and GNNModel base classes (Template Method)
│   ├── data/                # Planetoid loader (Cora, CiteSeer, PubMed) + synthetic graph tasks
│   ├── __init__.py          # Model registry: get_model(name, ...)
│   ├── graph.py             # EdgeIndex: edge lists + segment softmax/sum (used by GAT)
│   ├── graph_classification.py  # GraphBatch (block-diagonal batching) + sum/mean readout
│   ├── optim.py             # SGD and Adam optimizers
│   ├── trainer.py           # Training loop with validation-based checkpointing
│   └── utils.py             # Graph operators, activations, loss, BatchNorm, PairNorm, DropEdge
├── examples/                # Graph classification: sum vs mean aggregation, the 1-WL limit
├── tests/                   # Gradient checks (finite differences + PyTorch autograd) and unit tests
├── data/                    # Downloaded datasets (git-ignored)
├── docs/                    # Mathematical documentation
├── train.py                 # Command-line training script
├── pyproject.toml
└── README.md
```


## Documentation

| Document | Purpose |
|----------|---------|
| [`docs/mpnn.md`](docs/mpnn.md) | General MPNN theory |
| [`docs/gcn.md`](docs/gcn.md) | Exact GCN mathematical formulation |
| [`docs/gat.md`](docs/gat.md) | Exact GAT mathematical formulation |
| [`docs/gin.md`](docs/gin.md) | Exact GIN mathematical formulation |
| [`docs/GraphSAGE.md`](docs/GraphSAGE.md) | Exact GraphSAGE mathematical formulation |
| [`docs/appnp.md`](docs/appnp.md) | APPNP (and the MLP baseline) |
| [`docs/deep_gnn.md`](docs/deep_gnn.md) | Oversmoothing, DropEdge, PairNorm |
| [`docs/wl.md`](docs/wl.md) | WL test & GIN expressiveness (+ runnable demo) |

> **The README explains *how everything fits together*; the docs explain *the math in detail*.**


## Comparison Table

| Model | Message (M) | Aggregation | Update (U) | Learnable Aggregation | Attention | MLP | Inductive | Expressiveness |
|-------|-------------|-------------|------------|-----------------------|-----------|-----|-----------|----------------|
| **GCN** | $W h_j$ | Normalized sum | Linear + σ | ❌ | ❌ | ❌ | ❌ | Medium |
| **GAT** | $\alpha_{ij} W h_j$ | Weighted sum | Linear + σ | ✅ | ✅ | ❌ | ❌ | High |
| **GIN** | $h_j$ | **Sum** | **MLP** | ❌ | ❌ | ✅ | ❌ | **Very High** |
| **GraphSAGE** | $h_j$ | Mean | Linear + σ | ❌ | ❌ | ❌ | ✅* | Medium |
| **MPNN** | Arbitrary | Any | Any | ✅ | Optional | Optional | Optional | Maximal |

\* The mean aggregator only uses learned weights shared by all nodes, so a trained model applies to unseen nodes/graphs. This implementation trains full-batch; GraphSAGE's neighbour *sampling* is not implemented.


## Results

Standard public Planetoid split (Kipf & Welling, 2017), 2-layer models, hidden size 16, Adam (lr 0.01,
weight decay 5e-4), dropout 0.5, 200 epochs, test accuracy at the best validation epoch,
mean ± std over 10 seeds:

```sh
python train.py --model GCN --dataset cora --runs 10 --quiet
```

| Model | Cora | CiteSeer | PubMed | Published (Cora / CiteSeer / PubMed) |
|-------|------|----------|--------|--------------------------------------|
| **MLP** (no graph) | 57.5 ± 1.0 | | | |
| **GCN** | 82.1 ± 0.5 | 70.9 ± 0.8 | 79.2 ± 0.3 | 81.5 / 70.3 / 79.0 (Kipf & Welling) |
| **GAT** (1 head) | 80.1 ± 2.0 | | | |
| **GAT** (8 heads¹) | 82.8 ± 0.6 | | | 83.0 (Veličković et al.) |
| **GraphSAGE** (mean) | 81.1 ± 0.7 | | | |
| **GIN** | 60.2 ± 3.0 | | | |
| **APPNP**² | 83.5 ± 0.4 | 71.4 ± 0.5 | 80.3 ± 0.2 | — (evaluated on other splits / Cora-ML) |

¹ `--heads 8 --hidden 8 --dropout 0.6 --attn-dropout 0.6 --lr 0.005 --epochs 500 --patience 100`
² `--hidden 64`, K = 10, α = 0.1. Klicpera et al. evaluate on random splits (and Cora-ML), so their numbers are not directly comparable.

The MLP row is what the node features alone give: the graph adds about 25 points.
GIN is built for graph-level tasks (see [`docs/wl.md`](docs/wl.md) and `examples/graph_classification.py`, where
it is the only model that succeeds): unnormalised **sum** aggregation over high-degree citation nodes, with these
GCN-style hyper-parameters, is a poor fit for semi-supervised node classification.

**Depth** — a 16-layer GCN (`--layers 14`), Cora, 10 seeds:

| 16-layer GCN | Test accuracy |
|--------------|---------------|
| plain | 21.9 ± 4.1 |
| + PairNorm (`--norm pairnorm`) | 31.0 ± 4.7 |
| + DropEdge (`--drop-edge 0.3`) | 25.0 ± 5.8 |
| APPNP: 10 propagation steps, 2-layer MLP | 83.5 ± 0.4 |

Stacking layers collapses accuracy (oversmoothing, plus a much harder optimisation); PairNorm and DropEdge
only partly recover it, while decoupling propagation from depth (APPNP) avoids the problem
(see [`docs/deep_gnn.md`](docs/deep_gnn.md)).

**Speed** — one training step (forward + backward, 3-layer model) on Cora, CPU:

| Model | Before (loops, dense Laplacian) | Dense | Sparse (default in `train.py`) |
|-------|--------------------------------|-------|-------------------------------|
| GCN | 2,387 ms | 17 ms | 4.8 ms |
| GAT | 16,171 ms | 19 ms | 19 ms |
| GraphSAGE | 294 ms | 20 ms | 7.5 ms |
| GIN | 248 ms | 123 ms | 34 ms |

Every operator accepts a dense `ndarray` or a `scipy.sparse` matrix: layers only use `P @ H` and
`P.T @ G`, so the same code runs both (`python train.py --dense` for the dense version).

## Usage

### 1. Clone the repository

```sh
git clone https://github.com/HamzaGbada/GNN-Numpy.git
cd GNN-Numpy
```

### 2. Install dependencies

```sh
uv sync --extra test        # or: pip install -e ".[test]"
```

Runtime dependencies are only NumPy, SciPy (sparse matrices, dataset files) and Matplotlib (plots).

### 3. Activate the virtual environment

```sh
source .venv/bin/activate
```

### 4. Train a model

```sh
python train.py                                        # 2-layer GCN on Cora
python train.py --model GraphSAGE --dataset citeseer   # other model / dataset
python train.py --model GIN --runs 10 --quiet          # mean ± std over 10 seeds
python train.py --plot results/gcn_cora.png            # save learning curves (headless)
python train.py --model APPNP --hidden 64
python train.py --model GAT --heads 8 --hidden 8 --dropout 0.6 --attn-dropout 0.6 --lr 0.005
python train.py --model GCN --layers 14 --norm pairnorm  # deep GCN + PairNorm (or --drop-edge 0.3)
python train.py --help                                 # all options
```

Graph classification (sum vs mean aggregation, and the 1-WL limit — see [`docs/wl.md`](docs/wl.md)):

```sh
python examples/graph_classification.py
```

Datasets are downloaded on first use to `data/<name>/raw/`.

### 5. Use the library directly

```python
from core import get_model
from core.data import load_planetoid
from core.optim import Adam
from core.trainer import Trainer
from core.utils import GraphUtils

data = load_planetoid("cora")
model = get_model("GCN", data.num_features, 16, data.num_classes, layers=0, dropout=0.5, seed=0)
optimizer = Adam(model, lr=0.01, weight_decay=5e-4)

# Either the ready-made loop ...
Trainer(model, optimizer, data).fit(epochs=200)

# ... or every step by hand
logits = model.forward(data.X, data.A)                                    # forward
loss, grad = GraphUtils.softmax_cross_entropy(logits, data.y, data.train_mask)
model.backward(grad)                                                       # dL/dθ in layer.grads
optimizer.step()                                                           # θ ← θ - update
```

### 6. Run the tests

```sh
python -m pytest
```

The suite checks every analytic gradient (every layer, every model depth, with dropout, DropEdge,
PairNorm, multi-head attention and graph readouts) against finite differences, and — when PyTorch is
installed — against an independent PyTorch implementation using autograd (`tests/test_torch_oracle.py`,
skipped otherwise; the library itself never imports PyTorch).


## Note on Data Loading

`core/data/planetoid.py` reads the original Planetoid files (Cora, CiteSeer, PubMed) and reproduces the
standard public split of Kipf & Welling (2017): 20 labelled nodes per class for training, 500 for
validation, 1000 for testing. It produces exactly the same features, edges, labels and masks as
PyTorch Geometric's `Planetoid`, without needing PyTorch.

The raw files are pickles of NumPy arrays and SciPy sparse matrices, so SciPy is used to read them;
they are opened with a restricted unpickler that only accepts those classes.

All **GNN models and training logic** are implemented **purely in NumPy**.


## References

- **Gilmer et al. (2017)** — Neural Message Passing for Quantum Chemistry (MPNN framework)
- **Kipf & Welling (2017)** — Semi-Supervised Classification with Graph Convolutional Networks
- **Veličković et al. (2018)** — Graph Attention Networks
- **Xu et al. (2019)** — How Powerful are Graph Neural Networks? (GIN)
- **Hamilton et al. (2017)** — Inductive Representation Learning on Large Graphs (GraphSAGE)
- **Klicpera et al. (2019)** — Predict then Propagate: Graph Neural Networks meet Personalized PageRank (APPNP)
- **Rong et al. (2020)** — DropEdge: Towards Deep Graph Convolutional Networks on Node Classification
- **Zhao & Akoglu (2020)** — PairNorm: Tackling Oversmoothing in GNNs
- **Weisfeiler & Lehman (1968)** — The reduction of a graph to canonical form
- **Veličković (2022)** — [Message passing all the way up](https://arxiv.org/abs/2202.11097), arXiv:2202.11097

## License

MIT License
