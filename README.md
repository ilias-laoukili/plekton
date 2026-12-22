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
    <a href="https://github.com/ilias-laoukili/plekton/actions/workflows/verus.yml"><img src="https://github.com/ilias-laoukili/plekton/actions/workflows/verus.yml/badge.svg" alt="Verus"></a>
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

Optional extras add converters or small-graph diffusion without bloating the base install: `pip install "plekton[scipy]"`, `"plekton[networkx]"`, `"plekton[pyg]"`, `"plekton[diffusion]"`, or `"plekton[all]"`.

```python
import plekton
from plekton import sparsify

graph = plekton.generate_sbm(1_000, 4, p_in=0.05, p_out=0.002, seed=42)
scores = sparsify.approx_effective_resistance(graph, seed=42)
keep = sparsify.select_mask(graph, scores, "sampled", retention_ratio=0.5, seed=42)
sparse = graph.edge_subgraph(keep)
print(f"{graph.n_edges} edges, homophily {graph.metadata['homophily']:.2f}, {sparse.n_edges} kept")
```

Every generator returns a `plekton.Graph`: `n_nodes` nodes and a read-only `(E, 2)` int64 `edges` array listing each undirected edge once (`u < v`), plus optional `labels`, `x`, positive `weights`, and `edge_attrs`; `graph.edge_index` builds the PyG `(2, 2E)` layout on demand, and `graph.save_npz(path)` / `Graph.from_npz(path)` provide deterministic binary persistence. Every metric, fit, null-model, and sparsify function accepts a `Graph` (or an `(E, 2)` array with `n_nodes=`) and rejects malformed inputs instead of silently miscounting.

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

- **Generation** — sparse SBM, exact degree-corrected DC-SBM (Pareto or fitted θ), attributed cSBM (correlated features, noise models, triangle closing, stitching), Barabási–Albert, multi-attribute `mixing_graph` (IPF, group confinement, clustering rewiring, tie strengths, directed mode), **BTER** (`generate_bter` / `generate_bter_from_fit`, joint degree + clustering-by-degree reproduction), **Hyperbolic S¹/ℍ²** (`generate_hyperbolic`), and **AGM / BIGCLAM** overlapping communities (`generate_agm`, `generate_agm_from_communities`, `generate_overlapping_sbm`). Complexities and algorithms in [docs/models.md](https://github.com/ilias-laoukili/plekton/blob/main/docs/models.md).
- **Estimation (`plekton.fit`)** — method-of-moments DC-SBM fitting (`fit_blockmodel` → `generate_sbm_from_fit`), exact BTER estimation (`fit_bter` → `generate_bter_from_fit`), seeded label propagation, and SLPA overlapping communities (`overlapping_communities` → `generate_agm_from_communities`).
- **Metrics (`plekton.metrics`)** — edge, node, and degree-adjusted homophily, label informativeness (Platonov et al.), Dirichlet energy (standard & normalized), total effective resistance (Kirchhoff index), attribute mixing (Newman's *r*), local clustering, global transitivity, degree assortativity, components, density, degree summary, two-sample KS distance, and `evaluate_generation`, which compares generated graphs with reference graphs metric by metric (KS, Wasserstein-1, uniqueness, novelty).
- **Sparsification (`plekton.sparsify`)** — weighted Jacobi-PCG Spielman–Srivastava approximate effective resistance (with convergence diagnostics), true reweighted **spectral sparsification** (`spectral_sparsify` / `spectral_sparsify_weights`, independent & with-replacement), Serrano–Boguñá–Vespignani **disparity filter** (`disparity_filter_mask`, none / Bonferroni / BH), shortest-path metric backbone, and threshold / degree-aware / weighted-sampled selection with `guard="none" | "isolates" | "forest"`.
- **Null models (`plekton.null`)** — Erdős–Gallai `is_graphical`, simple exact-degree `configuration_model_simple`, Maslov–Sneppen `rewire_degree_preserving`, and Rayon-parallel thread-independent Monte Carlo `null_distribution` (built-in Rust metrics or custom Python callables).
- **Temporal graphs (`plekton.temporal`)** — three relational views (`SignalGraph` with zero-copy `without_edges()`, `EventGraph` with Perra ADN + exact Ogata-thinned Hawkes events, and `SnapshotGraph` with Markovian dynamic SBM), full `fit_*` → `generate_*_from_fit` bridges for all three views (OLS, Ogata Hawkes MLE, dynamic SBM persistence), inter-view conversions (`slice_time`, `to_snapshot_graph`, `to_static_graph`, `to_event_graph`), and schema-tagged `.npz` persistence.
- **Small-graph discrete diffusion (`plekton.diffusion`, optional `plekton[diffusion]`)** — DiGress-style `DiscreteGraphDiffusion` in pure PyTorch (deferred `torch` import, labelled & unlabelled variable-size graphs, `weights_only=True` checkpoints); `plekton.metrics.evaluate_generation` scores its samples.
- **Splits (`plekton.splits`)** — leakage-free group-disjoint splits (binary and multi-class stratified) and chronological splits with interval embargo.
- **Interop & I/O** — PyTorch Geometric (`pyg`, `hetero`), NetworkX (`nx`), SciPy CSR/COO (`scipy`), canonical JSON (`plekton.graph/v2` via `to_json` / `Graph.from_json`, which also reads the legacy `v1`), deterministic schema-tagged `.npz` (`Graph.save_npz` / `Graph.from_npz`), benchmark `presets`, and parameter `sweep`.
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
- **Simple graphs** — SBM, DC-SBM, cSBM, BA, BTER, Hyperbolic, AGM, and configuration-model generators emit simple undirected graphs; `plekton.Graph` refuses self-loops, duplicates, non-positive/non-finite weights, non-finite features, and bad dtypes.
- **Honest metrics** — undefined or threshold-skipped quantities return `None`, never a fabricated `0.0` ([trade-offs](https://github.com/ilias-laoukili/plekton/blob/main/docs/models.md#guarantees-and-trade-offs)).
- **Formally verified discrete kernels (`plekton-kernels`) & mathematical oracles** — ten combinatorial kernels (upper-triangle pair bijection, `O(N)` Erdős–Gallai graphicability, constructive Havel–Hakimi realization, Maslov–Sneppen double-edge swap, `Guard::Forest` union-find, connected-component counting, `Guard::Isolates` restoration, CSR offsets, overflow-free capacity budgets, and edge canonicalisation) are proven for all `N` (`∀ N`) in [Verus](https://github.com/verus-lang/verus) (Z3, zero `assume`/`admit`/`external_body`/`unsafe`, token-level sync enforced in CI), complemented by independent mathematical/differential/statistical oracles against `numpy.linalg.pinv`, `scipy.sparse.csgraph`, and `networkx` ([details & scope](https://github.com/ilias-laoukili/plekton/blob/main/docs/models.md#formal-verification-verus)).

## Documentation & Development

- [Documentation](https://plekton.anamorphlab.com/) — guides, and the Python and Rust API references
- [Examples](https://github.com/ilias-laoukili/plekton/blob/main/docs/examples.md) — ready-to-run Python recipes
- [Generative models and scaling](https://github.com/ilias-laoukili/plekton/blob/main/docs/models.md) — definitions, complexities, determinism, and references
- [JSON Schema reference](https://github.com/ilias-laoukili/plekton/blob/main/docs/json-schema.md) — `generate_from_config` input, `plekton.graph/v2` JSON (and the legacy `v1`), and schema-tagged `.npz` archives
- [Benchmarks](https://github.com/ilias-laoukili/plekton/blob/main/benchmarks/README.md) — methodology and reproduction commands
- [Why I wrote plekton](https://ilias.laoukili.com/en/blog/plekton/) — the blog post behind the project
- [Workspace & contributing guide (AGENTS.md)](https://github.com/ilias-laoukili/plekton/blob/main/AGENTS.md) — crate layout, build/test commands, and engineering invariants

## License

Apache-2.0 — see [LICENSE](https://github.com/ilias-laoukili/plekton/blob/main/LICENSE).
