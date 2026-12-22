# plekton (`crates/plekton-core`)

Pure-Rust synthetic graph generation engine:

- **SBM** — `O(N + E log N + K²)` geometric skip sampling (Batagelj & Brandes, 2005).
- **DC-SBM** — exact degree-corrected SBM via dyadic weight bucketing (`O(N + E log N + K² log² N)` expected time; guaranteed acceptance rate > 25% even under heavy Pareto tails), plus `generate_sbm_from_fit`.
- **cSBM** — contextual SBM with correlated Gaussian/Uniform/Laplacian node features (Cholesky covariance), label noise, triangle closing, and optional component stitching.
- **Barabási–Albert (BA)** — preferential attachment scale-free backbone.
- **Multi-attribute mixing graphs (`generate_mixing_graph`)** — simultaneous per-attribute homophily/heterophily targets via IPF, group confinement, degree caps, triangle-closing clustering, tie strengths, and directed popularity layers.
- **BTER (`generate_bter_core`)** — Block Two-Level Erdős–Rényi joint degree + clustering-by-degree reproduction.
- **Hyperbolic S¹/ℍ² (`generate_hyperbolic_core`)** — popularity-vs-similarity geometric graphs with power-law degrees and tunable clustering via temperature.
- **AGM / BIGCLAM (`generate_agm_core`, `generate_overlapping_sbm_core`)** — affiliation graphs with overlapping communities.
- **Degree-preserving null models** — Erdős–Gallai graphicability (`is_graphical`), Havel–Hakimi + Maslov–Sneppen simple-graph sampling (`configuration_model_simple`, `rewire_degree_preserving`), and Rayon-parallel thread-independent Monte Carlo testing (`null_distribution`).
- **Temporal graph cores** — coupled autoregressive node signals (`generate_coupled_signals_core`), Perra ADN + exact Ogata-thinned Hawkes event streams (`generate_temporal_events_core`, `fit_hawkes_params_core`), and Markovian dynamic SBM snapshots (`generate_temporal_snapshots_core`).

Zero Python or NumPy dependencies. Python bindings live in [`plekton-python`](https://github.com/ilias-laoukili/plekton/tree/main/crates/plekton-python).

## Quick Example

```rust
use plekton::generate_sbm_core;

let graph = generate_sbm_core(1_000, 4, 0.08, 0.005, Some(2.5), Some(42))?;
// `effective_h` is `None` for a graph without edges.
if let Some(h) = graph.effective_h {
    println!("{} nodes, {} edges, h = {h:.3}", graph.n_nodes, graph.canonical_edges.len());
}
```

See [docs/models.md](https://github.com/ilias-laoukili/plekton/blob/main/docs/models.md) and [docs/json-schema.md](https://github.com/ilias-laoukili/plekton/blob/main/docs/json-schema.md) for full parameter and JSON contract details.
