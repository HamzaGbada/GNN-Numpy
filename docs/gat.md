# GAT Numpy

## About

This is concise implementation of Graph Attention Network (GAT) for educational purpose using **Numpy**.

### The message-passing view

The theory behind this repository is *Message passing all the way up* (Veličković, 2022): any function of
interest over a graph can, in all likelihood, be written as pairwise message passing, just over a possibly
**modified graph**. In the code, that graph is what the model's `preprocess(A)` hook returns.
For GAT it is the input graph **plus self-loops**, so every node also attends to itself; the attention
coefficients are learned weights on the edges of that modified graph.


## Required theory

### Step 1: Data Representation

* **Adjacency Matrix $A$**:

  * Represents the graph structure where
    $A_{ij} = 1$ if there is an edge between nodes $i$ and $j$, and $0$ otherwise.
  * Self-loops are added (in `GAT.preprocess`), so every node also attends to itself:
    $$\tilde{A} = A + I$$
  * Only the *pattern* of $\tilde{A}$ is used (which pairs may attend); edge weights are ignored.

* **Input Feature Matrix $X$**:

  * Represents node features where each row corresponds to a node and each column corresponds to a feature.

### Step 2: Initialization

* **Weight Matrix $W^{(l)}$**:

  * Initialized for each GAT layer $l$.
  * Typically initialized using Xavier/Glorot initialization:
    $$W^{(l)} \sim \mathcal{U}\left(-\sqrt{\frac{6}{F_{in}+F_{out}}}, \sqrt{\frac{6}{F_{in}+F_{out}}}\right)$$

* **Attention Weight Vector $a^{(l)}$**:

  * Learnable vector used to compute attention coefficients.
  * Glorot-initialized as a $(2F_{out} \times 1)$ matrix:
    $$a^{(l)} \in \mathbb{R}^{2F_{out}}, \quad
    a^{(l)} \sim \mathcal{U}\left(-\sqrt{\frac{6}{2F_{out}+1}}, \sqrt{\frac{6}{2F_{out}+1}}\right)$$

* **Bias Vector $b^{(l)}$** (optional):

  * Initialized to zeros.


### Step 3: Forward Propagation

#### 3.1 Linear Feature Transformation

* Transform input features:
  $$H^{(l)} = X^{(l)} W^{(l)}$$


#### 3.2 Attention Score Computation

* For each edge $(i, j)$ where $\tilde{A}_{ij} = 1$, compute:
  $$e_{ij}^{(l)} =
  \text{LeakyReLU}
  \left(
  {a^{(l)}}^T
  \left[
  h_i^{(l)} || h_j^{(l)}
  \right]
  \right)$$


#### 3.3 Attention Coefficient Normalization

* Normalize attention scores across neighbors:
  $$\alpha_{ij}^{(l)} =
  \frac{\exp(e_{ij}^{(l)})}
  {\sum_{k \in \mathcal{N}(i)} \exp(e_{ik}^{(l)})}$$


#### 3.4 Feature Aggregation

* Aggregate neighbor features:
  $$H^{(l+1)} =
  \sigma
  \left(
  \sum_{j \in \mathcal{N}(i)}
  \alpha_{ij}^{(l)} h_j^{(l)}
  \right)$$

* $\sigma$ denotes a non-linear activation function (e.g., ELU or ReLU).

#### 3.5 Multi-Head Attention

* $K$ independent heads, each with its own $W^{(l,k)}$ and $a^{(l,k)}$, stabilise learning:
  * **hidden layers** concatenate them:
    $$h_i^{(l+1)} = \Big\Vert_{k=1}^{K} \sigma\left(\sum_{j} \alpha_{ij}^{(l,k)} W^{(l,k)} h_j^{(l)}\right)$$
  * the **output layer** averages them:
    $$h_i^{(L)} = \frac{1}{K}\sum_{k=1}^{K} \sum_{j} \alpha_{ij}^{(L,k)} W^{(L,k)} h_j^{(L-1)}$$
* In the code all heads are computed at once: $W = [W^{1} | \dots | W^{K}]$ has shape $(F_{in}, K F_{out})$,
  $XW$ is reshaped to $(N, K, F_{out})$, and every per-edge array gets a head axis $(E, K)$.
  Backward of the concatenation is a reshape; of the mean, each head receives $G / K$.
* **Attention dropout** (training only): each coefficient is kept with probability $1-p$ and rescaled,
  $\tilde{\alpha}_{ij} = \alpha_{ij} M_{ij} / (1-p)$, so every node sees a random subset of its neighbours.
  Backward: $\partial L/\partial \alpha = (\partial L/\partial \tilde{\alpha}) \odot M / (1-p)$.
* Veličković et al. use, on Cora, 8 heads of 8 units, 1 output head, dropout 0.6 on inputs and attention:
  `python train.py --model GAT --heads 8 --hidden 8 --dropout 0.6 --attn-dropout 0.6 --lr 0.005`


### Step 4: Loss Calculation

* **Categorical Cross-Entropy Loss** (node classification):
  $$L =
  -\frac{1}{N}
  \sum_{i=1}^{N}
  \sum_{c=1}^{C}
  Y_{ic} \log(\hat{Y}_{ic})$$


### Step 5: Backpropagation

* **Gradient Computation** (one layer, $Z = HW$, edge $k$ goes from $j$ to $i$, $G = \partial L/\partial H'$):

  1. Aggregation $h'_i = \sum_{k \to i} \alpha_k z_j + b$:
     $$\frac{\partial L}{\partial \alpha_k} = G_i \cdot z_j, \qquad \frac{\partial L}{\partial z_j} \mathrel{+}= \alpha_k G_i, \qquad \frac{\partial L}{\partial b} = \mathbf{1}^T G$$
  2. Softmax over the incoming edges of $i$:
     $$\frac{\partial L}{\partial e_k} = \alpha_k\left(\frac{\partial L}{\partial \alpha_k} - \sum_{k' \to i} \alpha_{k'} \frac{\partial L}{\partial \alpha_{k'}}\right)$$
  3. LeakyReLU, with $s_k = (Z a_l)_i + (Z a_r)_j$:
     $$\frac{\partial L}{\partial s_k} = \frac{\partial L}{\partial e_k}\cdot \text{LeakyReLU}'(s_k)$$
  4. Scores back to $a$ and $Z$ ($\delta^l_i = \sum_{k \to i} \partial L/\partial s_k$, $\delta^r_j = \sum_{k \text{ from } j} \partial L/\partial s_k$):
     $$\frac{\partial L}{\partial a_l} = Z^T \delta^l, \quad \frac{\partial L}{\partial a_r} = Z^T \delta^r, \quad \frac{\partial L}{\partial Z} \mathrel{+}= \delta^l a_l^T + \delta^r a_r^T$$
  5. Projection: $\partial L/\partial W = H^T\, \partial L/\partial Z$, $\;\partial L/\partial H = (\partial L/\partial Z)\, W^T$.

* **Implementation note — edge lists instead of $N \times N$ matrices.**
  The formulas above only involve edges, so the code (`core/GAT_scratch/layers.py`) stores the graph as
  an edge list sorted by destination (`core/graph.py`). Every per-node sum over incoming edges is a
  single `np.add.reduceat`, the softmax max-shift is `np.maximum.reduceat`, and there are no Python loops.
  Cost is $O(E\,F)$ time and memory instead of $O(N^2 F)$, which is what makes PubMed (19,717 nodes)
  tractable. `tests/test_sparse.py` checks that it equals the dense textbook formulation
  $\alpha = \text{softmax}_{\text{masked}}\big(\text{LeakyReLU}(s_l \mathbf{1}^T + \mathbf{1} s_r^T)\big)$.

* **Parameter Update**:
  $$\theta_{new} = \theta_{old} - \alpha \frac{\partial L}{\partial \theta}$$



### Step 6: Training Loop

* Repeat steps 3–5 for a fixed number of epochs or until convergence.



## References

* Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018). Graph attention networks. arXiv. https://arxiv.org/abs/1710.10903
* Veličković, P. (2022). Message passing all the way up. arXiv. https://arxiv.org/abs/2202.11097  


## Annexe


### **What “WL power” means (quick reminder)**

A GNN has **WL power** if it can distinguish **all graphs that the 1-WL (Weisfeiler–Lehman) test can distinguish**.

The 1-WL update is:

$$
h_i^{(l+1)} =
\text{HASH}\Big(
h_i^{(l)},
;{!{h_j^{(l)} : j \in \mathcal{N}(i)}!}
\Big)
$$

Key property:

> The multiset aggregation is **injective**.

If two neighborhoods differ (in counts or structure), WL will eventually detect it.


### GAT’s update rule

A single-head GAT layer:

$$
h_i^{(l+1)} =
\sum_{j \in \mathcal{N}(i)}
\alpha_{ij}^{(l)} W h_j^{(l)}
$$

where attention weights are:

$$
\alpha_{ij} =\frac{
\exp\big(a^\top [Wh_i \Vert Wh_j]\big)
}{
\sum_{k \in \mathcal{N}(i)}
\exp\big(a^\top [Wh_i \Vert Wh_k]\big)
}
$$

⚠️ **Softmax normalization is the key issue.**


### The core problem: attention = normalized weighted mean

Because of softmax:

$$
\sum_{j \in \mathcal{N}(i)} \alpha_{ij} = 1
$$

So GAT aggregation is:

$$
\boxed{
\text{GAT}(i) = \sum_j \alpha_{ij} x_j
}
$$

This is a **convex combination** of neighbor features.


### Why convex combinations are NOT injective

#### Consider two neighborhoods:

1. Neighborhood A

$$
{x, x, x}
$$

2. Neighborhood B

$$
{x, x}
$$

If attention scores are equal:

$$
\alpha = \frac{1}{|\mathcal{N}(i)|}
$$

Then:

$$
\sum \alpha x = x
$$

➡️ **Different multisets → same output**

❌ Not injective

❌ Not WL-powerful

---

### “But attention weights are learned!”

Yes — **but normalization still kills injectivity**.

Even if attention differs:

$$
\alpha_{ij} =
\frac{e^{s_{ij}}}{\sum_k e^{s_{ik}}}
$$

This enforces:

$$
\alpha_{ij} \in (0,1), \quad \sum_j \alpha_{ij} = 1
$$

So GAT can **reweight**, but it cannot:

* Encode **counts**
* Encode **multiplicity**
* Encode **degree information**


### Formal limitation (Xu et al., 2019)

The GIN paper proves:

> Any GNN whose aggregation is a **weighted mean**
> (including attention with softmax)
>
> **cannot be injective over multisets**

Therefore:

$$
\boxed{
\text{GAT} < \text{1-WL}
}
$$


### Multi-head attention does NOT fix it

Multi-head GAT:

$$
h_i = \Vert_{k=1}^K
\sum_j \alpha_{ij}^{(k)} W^{(k)} h_j
$$

Still:

* Each head is normalized
* Each head loses counts
* Concatenation doesn’t restore injectivity

❌ Still not WL-powerful


### Concrete counterexample (classic)

Two nodes:

#### Graph 1

* Node A has **2 neighbors** with feature `[1]`

#### Graph 2

* Node B has **3 neighbors** with feature `[1]`

For any GAT layer:

$$
h_A = h_B = [1]
$$

WL test **distinguishes** these nodes by degree.
GAT **cannot**.


### Why GIN succeeds where GAT fails

GIN uses:

$$
h_i^{(l+1)} =
\text{MLP}\left(
(1+\varepsilon) h_i + \sum_{j \in \mathcal{N}(i)} h_j
\right)
$$

Key differences:

| Aspect           | GAT           | GIN     |
|------------------|---------------|---------|
| Aggregation      | Weighted mean | **Sum** |
| Normalization    | Yes           | ❌ No    |
| Injective        | ❌             | ✅       |
| Counts preserved | ❌             | ✅       |
| WL power         | ❌             | ✅       |


### Intuition in one sentence

> **Attention tells you *who* matters, but normalization makes you forget *how many* neighbors you have.**

WL needs both.


### Important subtlety

⚠️ GAT is still extremely useful in practice:

* Learns importance
* Handles heterophily
* Works well on real data

But **theoretically**, it cannot match WL power.

---

### Final takeaway

$$
\boxed{
\text{GAT cannot reach WL power because softmax-normalized attention is not an injective multiset function}
}
$$