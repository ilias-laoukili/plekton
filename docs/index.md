# plekton

Fast synthetic graph generation and sparsification in Rust, with Python bindings.

*From Greek πλεκτόν ("woven").* SBM, degree-corrected SBM, attributed cSBM, Barabási–Albert, multi-attribute mixing graphs, BTER, hyperbolic S¹/ℍ² and AGM/BIGCLAM generators, plus degree-preserving null models, temporal graph views, blockmodel/BTER fitting, modern GNN metrics, spectral and disparity-filter sparsification, optional discrete diffusion and leakage-free splits. A fixed `seed` reproduces exact graphs and detections, and ten core discrete kernels (`plekton-kernels`) are formally verified for all `N` with Verus (Z3).

## Install

```bash
pip install plekton
```

Prebuilt wheels cover Linux, macOS and Windows on Python ≥ 3.11, with NumPy as the only base dependency. Optional extras add converters or small-graph diffusion: `pip install "plekton[scipy]"`, `"plekton[networkx]"`, `"plekton[pyg]"`, `"plekton[diffusion]"`, or `"plekton[all]"`.

## Quick start

```python
import plekton
from plekton import sparsify

graph = plekton.generate_sbm(1_000, 4, p_in=0.05, p_out=0.002, seed=42)
scores = sparsify.approx_effective_resistance(graph, seed=42)
keep = sparsify.select_mask(graph, scores, "sampled", retention_ratio=0.5, seed=42)
sparse = graph.edge_subgraph(keep)
print(f"{graph.n_edges} edges, homophily {graph.metadata['homophily']:.2f}, {sparse.n_edges} kept")
```

Every generator returns a `plekton.Graph`: `n_nodes` nodes and a read-only `(E, 2)` int64 `edges` array, plus optional `labels`, `x`, positive `weights` and `edge_attrs`.

## Benchmarks

Median of 3 timed runs (`python benchmarks/bench.py --quick`, Apple A18 Pro); SBM rows use K = 5, mean degree 10, homophily 0.75.

| Task | Engine | Nodes | Median (ms) |
|---|---|---:|---:|
| SBM | `plekton` | 10,000 | 3.53 |
| SBM | `networkx` | 10,000 | 691.81 |
| DC-SBM (γ = 2.5) | `plekton` | 10,000 | 9.08 |
| cSBM (F = 32) | `plekton` | 10,000 | 8.51 |
| BA (m = 5) | `plekton` | 10,000 | 1.29 |
| `mixing_graph` (2 attributes, degree 6) | `plekton` | 2,000 | 1.64 |

Edge counts, peak memory and the reproduction commands are in [benchmarks/README.md](https://github.com/ilias-laoukili/plekton/blob/main/benchmarks/README.md).

## Where next

- [Examples](examples.md) — ready-to-run recipes.
- [Generative models](models.md) — definitions, complexities, determinism and references.
- [JSON Schema](json-schema.md) — the `generate_from_config` input and the `plekton.graph/v2` output.
- [API reference](api/core.md) — every public module, generated from its docstrings.
