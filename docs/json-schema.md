# JSON Schema Reference

Machine-readable schemas live in [`schemas/graph.v2.schema.json`](https://github.com/ilias-laoukili/plekton/blob/main/schemas/graph.v2.schema.json) (`plekton.graph/v2`, the format plekton writes), [`schemas/graph.schema.json`](https://github.com/ilias-laoukili/plekton/blob/main/schemas/graph.schema.json) (`plekton.graph/v1`, a legacy format plekton still reads but no longer writes), and [`schemas/hetero_graph.schema.json`](https://github.com/ilias-laoukili/plekton/blob/main/schemas/hetero_graph.schema.json) (`plekton.hetero-graph/v1`), and are contract-tested by `crates/plekton-core/tests/schema.rs`.

## Config input (`generate_from_config`)

```json
{
  "model_type": "csbm",
  "seed": 42,
  "parameters": {
    "n_nodes": 1000,
    "n_communities": 5,
    "homophily": 0.8,
    "avg_degree": 10.0,
    "features_dim": 16,
    "mu": 1.0,
    "feature_dist": "gaussian",
    "theta_exponent": null,
    "feat_noise_ratio": 0.0,
    "ensure_connected": false,
    "m": null,
    "m0": null
  }
}
```

### `model_type`

| Value | Model |
|---|---|
| `"sbm"` | Stochastic Block Model / DC-SBM |
| `"csbm"` | Contextual SBM (topology + node features) |
| `"ba"` | Barabási–Albert preferential attachment |

### `parameters`

A parameter set for a model that does not use it is refused, except `homophily` and `avg_degree`, which `ba` ignores. `null` counts as not set, but these two and `ensure_connected` do not take it.

| Field | Type | Applies to | Description |
|---|---|---|---|
| `n_nodes` | int | all | Total number of nodes |
| `n_communities` | int | all | Number of community blocks |
| `homophily` | float `[0,1]` | SBM/cSBM | Target fraction of intra-community edges (no effect with one community) |
| `avg_degree` | float | SBM/cSBM | Target average node degree; refused if the communities are too small to reach it |
| `features_dim` | int | cSBM | Feature vector dimensionality (default `16`) |
| `mu` | float | cSBM | Signal-to-noise ratio (centroid separation, default `1.0`) |
| `feature_dist` | string | cSBM | `"gaussian"`, `"uniform"`, or `"laplacian"` |
| `theta_exponent` | float\|null | DC-SBM/cSBM | Pareto exponent $\gamma > 2$ for degree heterogeneity |
| `b_matrix` | float[]\|null | SBM/cSBM | Optional symmetric $K \times K$ mixing matrix (row-major) |
| `block_sizes` | int[]\|null | SBM | Optional block sizes summing to `n_nodes` |
| `theta` | float[]\|null | SBM | Optional degree weights, one per node, block 0 first (mutually exclusive with `theta_exponent`) |
| `feat_noise_ratio` | float `[0,1]` | cSBM | Fraction of nodes with noisy class labels for features |
| `ensure_connected` | bool | cSBM | Stitch disconnected components with random bridges |
| `m` | int\|null | BA | Edges added per new node (default `2`) |
| `m0` | int\|null | BA | Initial clique size (default `m`) |

---

## Graph output (`plekton.graph/v2`)

`plekton.to_json(graph)`, `plekton.generate_from_config(config_json)` and `plekton.nx.networkx_to_json(graph)` emit `plekton.graph/v2`. `Graph.from_json` reads both `plekton.graph/v2` and the legacy `plekton.graph/v1`.

```json
{
  "metadata": {
    "schema": "plekton.graph/v2",
    "plekton_version": "0.3.0",
    "n_nodes": 1000,
    "n_edges": 4985,
    "directed": false,
    "weighted": true,
    "seed": 42,
    "homophily": 0.802,
    "avg_degree_actual": 9.970,
    "n_components": 1,
    "transitivity_global": 0.041,
    "density": 0.00998,
    "assortativity": -0.012,
    "metrics_skipped": [
      {
        "metric": "clustering_mean_local",
        "reason": "this producer computes global transitivity only"
      }
    ]
  },
  "nodes": [
    { "id": 0, "community": 0, "features": [0.5, -1.2, 0.3] }
  ],
  "edges": [
    { "source": 0, "target": 12, "weight": 1.75 }
  ]
}
```

- **`metadata.schema` vs `metadata.plekton_version`**: `schema` (`"plekton.graph/v2"`) governs read compatibility. `plekton_version` is always stamped with the producer's SemVer string (like Parquet/ONNX `producer_version`) for provenance only and is never used to decide whether a file can be read. Exports are byte-deterministic for a given `plekton` version (zero timestamps or random IDs), and hashes change across `plekton` releases.
- **`directed` & edges**: undirected graphs (`"directed": false`) store each edge once with `source < target`; directed graphs (`"directed": true`) store each arc `(source, target)` once.
- **`weighted` & `edges[].weight`**: when `"weighted": true`, every edge carries a strictly positive finite `weight`; when `"weighted": false`, `weight` is omitted.
- **Optional `nodes[].community`**: unlike `v1`, `community` is optional in `v2` (omitted or `null` on unlabelled graphs), so an unlabelled `Graph` round-trips through `to_json` / `Graph.from_json` with `labels=None` and `homophily=null` (never fabricated as community `0`). Labels and features live on the nodes, so a graph without nodes loses them.
- **`seed`**: optional non-negative integer recording the generator seed (`generate_from_config` in Python draws and records a seed whenever the input omits one).
- **`features`**: present on nodes when `graph.x` is set (e.g., cSBM or `generate_hyperbolic(..., include_coords=True)`). Written as float64, each value the shortest decimal that reads back to the same double, so features (like weights) round-trip bit for bit. Features of a `v1` document read back as float32, the dtype `v1` was written from.
- **Producer metadata**: any other `graph.metadata` key, such as the parameters a generator records (`generate_hyperbolic` writes `model`, `avg_degree`, `gamma`, `temperature` and `mu`), is written after the keys above, in sorted order, and `Graph.from_json` reads it back into `Graph.metadata`. Values must be JSON-serialisable. Keys the format defines itself (`n_nodes`, `homophily`, `metrics_skipped`, ...) are always recomputed from the graph, never copied.
- **`original_id`** (optional, integer or string): written only by `plekton.nx.networkx_to_json` when the ids it keeps (the NetworkX ids, or an `original_id` attribute every node carries uniquely) are not already `0..n-1`. The Rust reader ignores it.
- **Honest nullable metrics**: `homophily` is always present (`null` when edgeless or unlabelled, with `metrics_skipped` explaining why). Optional structural metrics (`avg_degree_actual`, `transitivity_global`, `clustering_mean_local`, `density`, `assortativity`) are omitted when undefined or threshold-skipped (`transitivity_global` above 20 000 nodes), with a matching `metrics_skipped` entry; readers accept omitted or `null` and never substitute `0.0`.

---

## Legacy graph input (`plekton.graph/v1`)

plekton 0.1.x wrote `plekton.graph/v1`. plekton no longer writes it, but `Graph.from_json` (and so `to_networkx` and `to_pyg`) still reads it, and [`schemas/graph.schema.json`](https://github.com/ilias-laoukili/plekton/blob/main/schemas/graph.schema.json) describes it, frozen:

- Requires `"schema": "plekton.graph/v1"`, `"community"` on every node, and forbids `"directed": true` and edge `"weight"`.
- An unlabelled graph was written with every node in community `0`, a placeholder the required field forced, and a `null` homophily; such a file reads back with labels of `0`.
- `clustering_coeff`, a deprecated alias of `transitivity_global`, is ignored on read.

---

## Deterministic binary `.npz` archives & checkpoints

For large graphs, temporal views, and arbitrary `edge_attrs`, `plekton` provides byte-deterministic `.npz` persistence (fixed ZIP timestamps, sorted entries, `allow_pickle=False`) using the same `plekton_schema` (compatibility key) + `plekton_version` (provenance only) header convention:

| Container | Schema identifier | Writer / Reader |
|---|---|---|
| `plekton.Graph` | `plekton.graph/v2` | `g.save_npz(path)` / `Graph.from_npz(path)` |
| `plekton.temporal.SignalGraph` | `plekton.signal-graph/v1` | `sg.save_npz(path)` / `SignalGraph.from_npz(path)` |
| `plekton.temporal.EventGraph` | `plekton.event-graph/v1` | `eg.save_npz(path)` / `EventGraph.from_npz(path)` |
| `plekton.temporal.SnapshotGraph` | `plekton.snapshot-graph/v1` | `sn.save_npz(path)` / `SnapshotGraph.from_npz(path)` |
| `plekton.diffusion.DiscreteGraphDiffusion` | `plekton.diffusion/v1` | `model.save(path)` / `DiscreteGraphDiffusion.load(path)` (`weights_only=True`) |
