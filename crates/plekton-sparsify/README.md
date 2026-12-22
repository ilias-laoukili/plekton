# plekton-sparsify

Principled edge-sparsification strategies for undirected graphs in pure Rust (parallelized with Rayon):

- **Weighted effective resistance & spectral sparsification (`approx_er`, `spectral::sparsify_spectral`)** — approximate effective resistance via Spielman–Srivastava Johnson–Lindenstrauss projection and a nullspace-projected Jacobi-preconditioned conjugate-gradient Laplacian solver (with convergence diagnostics and `total_effective_resistance`), paired with unbiased reweighted spectral sparsification (`SpectralMode::Independent` / `SpectralMode::WithReplacement`).
- **Unweighted ER sampling (`sparsify_resistance_sampled`)** — weighted sampling without replacement by approximate effective resistance (kept edges are not reweighted, so there is no spectral guarantee).
- **Disparity filter (`disparity::disparity_filter`)** — Serrano–Boguñá–Vespignani weighted backbone extraction with optional Bonferroni or Benjamini–Hochberg multiple-testing corrections.
- **Metric backbone (`backbone`, `sparsify_metric_backbone`)** — keeps only shortest-path-preserving edges.
- **Score-driven selection (`Strategy::Threshold`, `Strategy::DegreeAware`, `Strategy::Sampled`)** — paired with `plekton-metrics` similarity scores (`Jaccard`, `AdamicAdar`, `DegreeProduct`, `FeatureCosine`) and a `Guard`: `Guard::Off`, `Guard::Isolates` (gives every non-isolated node its highest-scoring edge back), or `Guard::Forest` (retains a maximum-weight spanning forest so every connected component stays connected).
