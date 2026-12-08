<div align="center">
  <p>
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ilias-laoukili/plekton/main/assets/logo-dark.svg">
      <img src="https://raw.githubusercontent.com/ilias-laoukili/plekton/main/assets/logo.svg" alt="plekton logo" width="96">
    </picture>
  </p>

  <h1>plekton</h1>

  <p>Fast synthetic graph generation and sparsification in Rust, with Python bindings.</p>

  <p>
    <a href="https://github.com/ilias-laoukili/plekton/actions/workflows/ci.yml"><img src="https://github.com/ilias-laoukili/plekton/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <a href="https://pypi.org/project/plekton/"><img src="https://img.shields.io/pypi/v/plekton" alt="PyPI"></a>
    <a href="https://crates.io/crates/plekton"><img src="https://img.shields.io/crates/v/plekton" alt="crates.io"></a>
    <a href="https://github.com/ilias-laoukili/plekton/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
    <a href="https://plekton.anamorphlab.com/"><img src="https://img.shields.io/badge/docs-latest-blue.svg" alt="Documentation"></a>
  </p>
</div>

*From Greek πλεκτόν ("woven").* Like crochet — where every stitch depends on local topology and resists naïve mechanization — `plekton` automates the synthesis and sparsification of structured graphs.

## Quick start

Prebuilt wheels cover Linux (x86-64, aarch64), macOS (arm64, x86-64) and Windows (x86-64) on Python ≥ 3.11, with NumPy as the only base dependency:

```bash
pip install plekton
```

Optional extras add zero-JSON converters without bloating the base install: `pip install "plekton[scipy]"`, `"plekton[networkx]"`, `"plekton[pyg]"`, or `"plekton[all]"`.

```python
import plekton
from plekton import sparsify

graph = plekton.generate_sbm(1_000, 4, p_in=0.05, p_out=0.002, seed=42)
scores = sparsify.approx_effective_resistance(graph, seed=42)
keep = sparsify.select_mask(graph, scores, "sampled", retention_ratio=0.5, seed=42)
sparse = graph.edge_subgraph(keep)
print(f"{graph.n_edges} edges, homophily {graph.metadata['homophily']:.2f}, {sparse.n_edges} kept")
```

Every generator returns a `plekton.Graph`: `n_nodes` nodes and a read-only `(E, 2)` int64 `edges` array listing each undirected edge once (`u < v`), plus optional `labels`, `x`, and `edge_attrs`; `graph.edge_index` builds the PyG `(2, 2E)` layout on demand. Every metric, fit, and sparsify function accepts a `Graph` (or an `(E, 2)` array with `n_nodes=`) and rejects malformed inputs instead of silently miscounting.

## Benchmarks

Measured with `python benchmarks/bench.py --quick` on an Apple A18 Pro (Darwin arm64, Python 3.11.17), fresh subprocess per task, median of 3 timed runs after 1 warm-up (SBM rows: K = 5, mean degree 10, homophily 0.75):

| Task | Engine | Nodes | Edges | Median (ms) | Peak RAM (MiB) |
|---|---|---:|---:|---:|---:|
| SBM | `plekton` | 10,000 | 49,919 | 3.53 | 36.2 |
| SBM | `networkx` | 10,000 | 49,658 | 691.81 | 51.1 |
| DC-SBM (γ = 2.5) | `plekton` | 10,000 | 49,372 | 9.08 | 36.6 |
| cSBM (F = 32) | `plekton` | 10,000 | 49,919 | 8.51 | 37.6 |
| BA (m = 5) | `plekton` | 10,000 | 49,985 | 1.29 | 36.8 |
| `mixing_graph` (2 attributes, degree 6) | `plekton` | 2,000 | 6,000 | 1.64 | 39.0 |

Peak RAM is whole-process `ru_maxrss` (Python interpreter included); NetworkX is the only external engine in the script. See [benchmarks/README.md](https://github.com/ilias-laoukili/plekton/blob/main/benchmarks/README.md) to reproduce.

## Features

- **Generation** — sparse SBM, exact degree-corrected DC-SBM (Pareto or fitted θ), attributed cSBM (correlated features, noise models, triangle closing, stitching), Barabási–Albert, and multi-attribute `mixing_graph` (IPF, group confinement, clustering rewiring, tie strengths, directed mode). Complexities and algorithms in [docs/models.md](https://github.com/ilias-laoukili/plekton/blob/main/docs/models.md).
- **Estimation (`plekton.fit`)** — method-of-moments DC-SBM fitting (`fit_blockmodel` → `generate_sbm_from_fit`), seeded label propagation, and SLPA overlapping communities.
- **Metrics (`plekton.metrics`)** — edge homophily, attribute mixing (Newman's *r*), local clustering, global transitivity, degree assortativity, components, density, degree summary, and two-sample KS distance.
- **Sparsification (`plekton.sparsify`)** — Spielman–Srivastava approximate effective resistance (Rayon-parallelized CG), metric backbone, and threshold / degree-aware / weighted-sampled selection over Jaccard, Adamic–Adar, degree-product, or feature-cosine scores. `"sampled"` does not reweight kept edges (no spectral guarantee); `guard="isolates"` prevents isolated nodes without preserving connectivity.
- **Splits (`plekton.splits`)** — leakage-free group-disjoint splits (binary and multi-class stratified) and chronological splits with interval embargo.
- **Interop & utilities** — PyTorch Geometric (`pyg`, `hetero`), NetworkX (`nx`), SciPy CSR/COO (`scipy`), canonical JSON (`to_json`), benchmark `presets`, and parameter `sweep`.
- **Entity graphs (Rust)** — `plekton-entity` turns CSV/TSV/JSONL records into heterogeneous entity graphs with temporal joins, tumbling windows, DOT, and `plekton.hetero-graph/v1` export.

## Example: multi-attribute mixing

```python
import plekton

# 600 people in households of 6: heterophilous on sex, homophilous on age band.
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
marriage.metadata["mixing"]["age"]  # within ≈ 0.81 for a target of 0.8 (random: 0.33)
```

More recipes (cSBM + PyG, fit → regenerate → sparsify, SLPA + leakage-free splits, SciPy/NetworkX/PyG interop) live in [docs/examples.md](https://github.com/ilias-laoukili/plekton/blob/main/docs/examples.md).

## Guarantees

- **Deterministic** — fixed `seed` reproduces exact graphs and detections via `ChaCha8Rng`, pinned by cross-OS golden tests ([details & scope](https://github.com/ilias-laoukili/plekton/blob/main/docs/models.md#determinism)); `seed=None` draws a seed and records it in `graph.metadata["seed"]`.
- **Lean** — `import plekton` depends only on NumPy; optional converters stay behind extras.
- **Zero-copy** — canonical edges, labels, and features cross from Rust without copying (16 B/edge; PyG `edge_index` built on demand).
- **Simple graphs** — SBM, DC-SBM, cSBM, and BA emit simple undirected graphs; `plekton.Graph` refuses self-loops, duplicates, non-finite features, and bad dtypes.
- **Honest metrics** — undefined or threshold-skipped quantities return `None`, never a fabricated `0.0` ([trade-offs](https://github.com/ilias-laoukili/plekton/blob/main/docs/models.md#guarantees-and-trade-offs)).

## Documentation & Development

- [Documentation](https://plekton.anamorphlab.com/) — guides, and the Python and Rust API references
- [Examples](https://github.com/ilias-laoukili/plekton/blob/main/docs/examples.md) — ready-to-run Python recipes
- [Generative models and scaling](https://github.com/ilias-laoukili/plekton/blob/main/docs/models.md) — definitions, complexities, determinism, and references
- [JSON Schema reference](https://github.com/ilias-laoukili/plekton/blob/main/docs/json-schema.md) — `generate_from_config` input and `plekton.graph/v1` output
- [Benchmarks](https://github.com/ilias-laoukili/plekton/blob/main/benchmarks/README.md) — methodology and reproduction commands
- [Why I wrote plekton](https://ilias.laoukili.com/en/blog/plekton/) — the blog post behind the project
- [Workspace & contributing guide (AGENTS.md)](https://github.com/ilias-laoukili/plekton/blob/main/AGENTS.md) — crate layout, build/test commands, and engineering invariants

## License

Apache-2.0 — see [LICENSE](https://github.com/ilias-laoukili/plekton/blob/main/LICENSE).
