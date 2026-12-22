# plekton-metrics

Domain-agnostic structural graph-metric primitives operating directly on plain `&[(usize, usize)]` edge lists — no graph object or wrapper type required.

## Modules

- `homophily` — edge, node, and degree-adjusted homophily plus label informativeness (`Result<Option<f64>, MissingLabel>`: `None` when undefined, `Err(MissingLabel)` if an edge endpoint is out of range)
- `dirichlet` — unnormalized and degree-normalized Dirichlet energy of node features (`Option<f64>`)
- `mixing` — categorical attribute mixing (`within`, `random`, Newman's `r`)
- `clustering` — mean local clustering coefficient (`Option<f64>`: `None` above its size threshold or without nodes)
- `transitivity` — global transitivity `3 * triangles / open_triplets` (`Option<f64>`)
- `assortativity` — Newman's degree assortativity `r` (`Option<f64>`)
- `components` — connected-component count
- `density` — undirected edge density (`Option<f64>`: `None` below two nodes)
- `degree_distribution` — degree sequence, summary (`mean`, `max`, `p50`, `p90`, `p99`, `gini`), and two-sample KS distance
- `similarity` — per-edge Jaccard, Adamic–Adar, degree product, and feature cosine scores
- `skipped` — `SkippedMetric` explaining why any `Option<f64>` metric returned `None`

## Example

```rust
use plekton_metrics::{
    clustering::compute_clustering_coefficient,
    density::density,
    homophily::compute_homophily,
};

let edges = [(0, 1), (1, 2), (2, 0)];
let communities = [0, 0, 1];
assert!(matches!(compute_homophily(&edges, &communities), Ok(Some(_))));
assert_eq!(compute_clustering_coefficient(3, &edges), Some(1.0));
assert_eq!(density(3, edges.len()), Some(1.0));
```
