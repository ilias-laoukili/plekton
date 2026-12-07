# Examples

Ready-to-run Python recipes for `plekton`. Every generator returns a `plekton.Graph` with canonical undirected edges `(E, 2)` (`u < v`, read-only) and optional `labels`, `x`, `edge_attrs`, and `metadata`.

## Multi-attribute mixing (`mixing_graph`)

Simultaneous heterophily on one attribute and homophily on another, confined inside households with exact degree-1 matchings:

```python
import plekton

# 600 people in households of 6. Marry inside the household:
# heterophilous on sex, homophilous on age band.
n = 600
sex = ["female", "male"] * (n // 2)
age = [("18-34", "35-54", "55+")[(i // 2) % 3] for i in range(n)]
households = [f"h{i // 6}" for i in range(n)]

marriage = plekton.mixing_graph(
    n,
    attributes={"sex": sex, "age": age},
    groups=households,
    degrees=[1] * n,
    max_degree=1,
    mixing={"sex": {"within": 0.0}, "age": {"within": 0.8}},
    seed=42,
)
marriage.edges                      # read-only int64 array of shape (300, 2)
marriage.metadata["mixing"]["sex"]  # {'target': 0.0, 'within': 0.0, 'random': 0.5, 'r': -1.0}
marriage.metadata["mixing"]["age"]  # within ≈ 0.80 for a target of 0.8 (random: 0.33)
```

## Attributed, heavy-tailed graphs (cSBM with degree correction)

```python
import plekton

graph = plekton.generate_csbm(
    n_nodes=10_000,
    n_communities=5,
    homophily=0.75,
    avg_degree=10.0,
    feat_dim=64,
    mu=1.5,
    theta_exponent=2.5,  # exact degree-corrected heavy tail
    seed=42,
)
# graph.edges: int64 (E, 2) · graph.x: float32 (10000, 64) · graph.labels: int64 (10000,)
# graph.edge_index: int64 (2, 2E), every edge in both directions, for PyG
```

## Fit → regenerate → sparsify → measure

```python
import plekton

graph = plekton.generate_sbm(500, 4, p_in=0.15, p_out=0.01, seed=0)

# Estimate the blockmodel on the graph's own labels, then regenerate from the fit.
fitted = plekton.fit.fit_blockmodel(graph)
regenerated = plekton.generate_sbm_from_fit(
    500, fitted["block_sizes"], fitted["b_matrix"], theta=fitted["theta"], seed=1
)

# Keep half of the edges, sampled by approximate effective resistance
# (without reweighting — edge-score selection, no spectral guarantee).
resistance = plekton.sparsify.approx_effective_resistance(graph, seed=42)
keep = plekton.sparsify.select_mask(graph, resistance, "sampled", retention_ratio=0.5, seed=42)
sparse = graph.edge_subgraph(keep)  # same nodes and labels, half the edges

# Metrics return None, never a fabricated 0.0, when a quantity is undefined.
print(plekton.metrics.homophily(sparse))
print(plekton.metrics.degree_summary(sparse))
```

## Overlapping communities (SLPA) and leakage-free splits

```python
import plekton

# Two 8-cliques joined through node 16, which SLPA places in both communities.
circle_a = [(a, b) for a in range(8) for b in range(a + 1, 8)]
circle_b = [(a, b) for a in range(8, 16) for b in range(a + 1, 16)]
bridge = [(v, 16) for v in (0, 1, 2, 3, 8, 9, 10, 11)]
graph = plekton.Graph(circle_a + circle_b + bridge, n_nodes=17)
communities = plekton.fit.overlapping_communities(graph, seed=1)

# Group-disjoint split (returns boolean masks of length N): no household straddles splits.
# Supports binary or multi-class integer `labels` for stratification.
households = [f"h{i // 4}" for i in range(400)]
train_mask, val_mask, test_mask = plekton.splits.grouped_split(
    households, fracs=(0.64, 0.16, 0.20), seed=0
)
```

Like every graph function, `plekton.fit.overlapping_communities` takes a `plekton.Graph`, or an `(E, 2)` edge array with `n_nodes=`.

## Interoperability (SciPy, NetworkX, PyG)

Optional extras (`pip install "plekton[scipy]"`, `networkx`, `pyg`, or `all`) convert directly from NumPy arrays without JSON round-trips:

```python
import plekton
from plekton.nx import to_networkx
from plekton.pyg import to_pyg
from plekton.scipy import from_scipy_sparse, to_scipy_sparse

graph = plekton.generate_csbm(500, 4, homophily=0.75, avg_degree=8.0, feat_dim=16, mu=1.5, seed=0)

csr = to_scipy_sparse(graph, fmt="csr")    # symmetric (N, N) CSR adjacency
roundtrip = from_scipy_sparse(csr)         # back to plekton.Graph (lexicographic edge order)
nx_graph = to_networkx(graph)              # networkx.Graph with community & features
pyg_data = to_pyg(graph)                   # torch_geometric.data.Data (x, y, edge_index)
```
