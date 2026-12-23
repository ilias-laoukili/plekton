# plekton

Fast, deterministic synthetic graph generation, estimation, metrics, and sparsification in Rust — with zero-copy Python bindings.

*From Greek πλεκτόν ("woven").* SBM, degree-corrected SBM, attributed cSBM, Barabási–Albert, multi-attribute mixing graphs, BTER, hyperbolic S¹/ℍ² and AGM/BIGCLAM generators, plus degree-preserving null models, temporal graph views, blockmodel/BTER fitting, modern GNN metrics, spectral and disparity-filter sparsification, optional discrete diffusion and leakage-free splits — all backed by one immutable `plekton.Graph` with cross-OS seed reproducibility.

## Install

```bash
pip install plekton
```

Prebuilt wheels cover Linux, macOS and Windows on Python ≥ 3.11, with NumPy as the only base dependency. Optional extras add converters or small-graph diffusion: `pip install "plekton[scipy]"`, `"plekton[networkx]"`, `"plekton[pyg]"`, `"plekton[diffusion]"`, or `"plekton[all]"`.

## Quick start

```python
import plekton
from plekton import metrics, sparsify

graph = plekton.generate_sbm(1_000, 4, p_in=0.05, p_out=0.002, seed=42)
scores = sparsify.approx_effective_resistance(graph, seed=42)
keep = sparsify.select_mask(
    graph, scores, "sampled", retention_ratio=0.5, guard="forest", seed=42,
)
sparse = graph.edge_subgraph(keep)
print(
    f"{graph.n_edges} edges -> {sparse.n_edges} kept, "
    f"homophily {metrics.homophily(sparse):.2f}, "
    f"components {metrics.components(sparse)}",
)
```

Every generator returns a `plekton.Graph`: `n_nodes` nodes and a read-only `(E, 2)` int64 `edges` array, plus optional `labels`, `x`, positive `weights` and `edge_attrs`.

## Capabilities

<div class="plekton-chart-wrap">
  <img class="plekton-chart plekton-chart-light" src="assets/capabilities.svg" alt="plekton capabilities overview across generation, estimation, metrics, sparsification, temporal views, and workflows" width="800">
  <img class="plekton-chart plekton-chart-dark" src="assets/capabilities-dark.svg" alt="plekton capabilities overview across generation, estimation, metrics, sparsification, temporal views, and workflows" width="800">
</div>

## Benchmarks & Comparison

<div class="plekton-chart-wrap">
  <img class="plekton-chart plekton-chart-light" src="assets/bench-speed.svg" alt="plekton generation latency and peak memory benchmarks versus NetworkX" width="800">
  <img class="plekton-chart plekton-chart-dark" src="assets/bench-speed-dark.svg" alt="plekton generation latency and peak memory benchmarks versus NetworkX" width="800">
</div>

Full 100k-node numbers, methodology and reproduction commands are in [benchmarks/README.md](https://github.com/ilias-laoukili/plekton/blob/main/benchmarks/README.md).

<div class="plekton-chart-wrap">
  <img class="plekton-chart plekton-chart-light" src="assets/comparison.svg" alt="Comparison of plekton with NetworkX, igraph/graph-tool, and PyTorch Geometric" width="800">
  <img class="plekton-chart plekton-chart-dark" src="assets/comparison-dark.svg" alt="Comparison of plekton with NetworkX, igraph/graph-tool, and PyTorch Geometric" width="800">
</div>

## Where next

- [Examples](examples.md) — ready-to-run recipes.
- [Generative models](models.md) — definitions, complexities, determinism and references.
- [JSON Schema](json-schema.md) — the `generate_from_config` input and the `plekton.graph/v2` output.
- [API reference](api/core.md) — every public module, generated from its docstrings.
