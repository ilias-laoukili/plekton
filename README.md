<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ilias-laoukili/plekton/main/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/ilias-laoukili/plekton/main/assets/logo.svg" alt="plekton logo" width="160">
  </picture>

  <h1>plekton</h1>

  <p>Fast, deterministic synthetic graph generation, estimation, metrics, and sparsification in Rust — zero-copy NumPy bindings, reproducible JSON/NPZ output, and optional PyG, NetworkX, and SciPy interop.</p>

  <p>
    <a href="https://github.com/ilias-laoukili/plekton/actions/workflows/ci.yml"><img src="https://github.com/ilias-laoukili/plekton/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <a href="https://pypi.org/project/plekton/"><img src="https://img.shields.io/pypi/v/plekton" alt="PyPI"></a>
    <a href="https://crates.io/crates/plekton"><img src="https://img.shields.io/crates/v/plekton" alt="crates.io"></a>
    <a href="https://github.com/ilias-laoukili/plekton/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
    <a href="https://plekton.anamorphlab.com/"><img src="https://img.shields.io/badge/docs-latest-blue.svg" alt="Documentation"></a>
  </p>
</div>

`plekton` synthesizes structured static and temporal graphs, fits generative models from observed networks, measures structural properties, and sparsifies edges — all over one immutable, zero-copy `plekton.Graph` backed by NumPy arrays.

Named after Greek *πλεκτόν* ("woven") — like crochet, where every stitch depends on local topology and resists naïve mechanization.

---

## Why `plekton`?

- **Native speed, tiny footprint:** Pure Rust engine with zero-copy NumPy arrays (`16 B/edge`, GIL released on every native call) and prebuilt wheels for Linux, macOS, and Windows (Python ≥ 3.11). NumPy is the only base dependency.
- **End-to-end synthetic graph workflows:** Static, degree-corrected, attributed, geometric, overlapping, and temporal generators, `fit_* → generate_*` calibration bridges, degree-preserving null models, structural metrics, spectral/disparity sparsification, and leakage-free splits in one coherent API.
- **Honest metrics, strict inputs:** Undefined or threshold-skipped quantities return `None` — never a fabricated `0.0`. Malformed inputs (self-loops, duplicates, non-positive or non-finite weights, invalid dtypes, and explosive allocations) are rejected immediately instead of silently miscounting.
- **Reproducible by default:** A fixed `seed` reproduces the exact same graph, labels, features, detections, and sparsified edges across runs and operating systems (`seed=None` draws a seed and records it in `graph.metadata["seed"]`), paired with deterministic `.npz` and canonical JSON (`plekton.graph/v2`) persistence.
- **Zero dependency bloat:** `import plekton` pulls only NumPy. PyTorch Geometric, NetworkX, SciPy, and PyTorch discrete diffusion remain opt-in extras.

### Scope and limits

- Not a replacement for NetworkX, igraph, or graph-tool for general-purpose graph analytics (shortest paths, flows, centralities, isomorphism, or layout/plotting).
- `plekton.diffusion` targets small graphs (dense `O(N²)` PyTorch tensors), not million-node networks.
- `plekton.temporal` covers stationary canonical processes (coupled AR(1) signals, activity-driven + per-source Hawkes events, Markovian dynamic SBM); time-varying node sets `V(t)` and multivariate dyadic Hawkes processes are out of scope for v0.2.
- `plekton.Graph` represents simple graphs (no self-loops or parallel multi-edges); directed mode is supported where explicitly documented (`mixing_graph`, `EventGraph`, `SnapshotGraph`).

### Sample Output

```text
>>> graph  = plekton.generate_sbm(1_000, 4, p_in=0.05, p_out=0.002, seed=42)
>>> scores = sparsify.approx_effective_resistance(graph, seed=42)
>>> keep   = sparsify.select_mask(graph, scores, "sampled", retention_ratio=0.5, guard="forest", seed=42)
>>> sparse = graph.edge_subgraph(keep)

graph : Graph(n_nodes=1000, n_edges=7040, labels)
stats : homophily=0.892  adj_homophily=0.856  transitivity=0.040  components=1
sparse: Graph(n_nodes=1000, n_edges=3520, labels)  homophily=0.888  components=1
```

```text
>>> marriage = plekton.mixing_graph(
...     600, attributes={"sex": sex, "age": age}, groups=households,
...     degrees=[1] * 600, max_degree=1,
...     mixing={"sex": {"within": 0.0}, "age": {"within": 0.8}}, seed=42,
... )

sex: {'target': 0.0, 'within': 0.0,  'random': 0.5,   'r': -1.0}
age: {'target': 0.8, 'within': 0.81, 'random': 0.333, 'r': 0.715}
```

---

## Capabilities

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ilias-laoukili/plekton/main/assets/capabilities-dark.svg">
    <img src="https://raw.githubusercontent.com/ilias-laoukili/plekton/main/assets/capabilities.svg" alt="plekton capabilities overview across generation, estimation, metrics, sparsification, temporal views, and workflows" width="800">
  </picture>
</p>

> **Honest boundary:** `plekton` focuses on graph synthesis, model fitting, structural evaluation, and edge sparsification — plus `plekton-entity` in Rust for building heterogeneous entity graphs from CSV/TSV/JSONL streams. General-purpose graph algorithms and visualization belong to dedicated tools like NetworkX, igraph, or graph-tool.

---

## Benchmarks & Comparison

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ilias-laoukili/plekton/main/assets/bench-speed-dark.svg">
    <img src="https://raw.githubusercontent.com/ilias-laoukili/plekton/main/assets/bench-speed.svg" alt="plekton generation latency and peak memory benchmarks versus NetworkX" width="800">
  </picture>
</p>

See [benchmarks/README.md](https://github.com/ilias-laoukili/plekton/blob/main/benchmarks/README.md) for methodology, full 100k-node numbers, and reproduction commands.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ilias-laoukili/plekton/main/assets/comparison-dark.svg">
    <img src="https://raw.githubusercontent.com/ilias-laoukili/plekton/main/assets/comparison.svg" alt="Comparison of plekton with NetworkX, igraph/graph-tool, and PyTorch Geometric" width="800">
  </picture>
</p>

---

## Quick Start

### Install

```bash
# Base install (NumPy only)
pip install plekton

# Optional extras
pip install "plekton[scipy]"       # SciPy CSR/COO interop
pip install "plekton[networkx]"    # NetworkX conversion
pip install "plekton[pyg]"         # PyTorch Geometric Data / HeteroData
pip install "plekton[diffusion]"   # Small-graph discrete diffusion (PyTorch)
pip install "plekton[all]"         # Everything

# Rust crate
cargo add plekton
```

### Generate and sparsify

```python
import plekton
from plekton import metrics, sparsify

graph = plekton.generate_sbm(1_000, 4, p_in=0.05, p_out=0.002, seed=42)
scores = sparsify.approx_effective_resistance(graph, seed=42)
keep = sparsify.select_mask(
    graph, scores, "sampled", retention_ratio=0.5, guard="forest", seed=42,
)
sparse = graph.edge_subgraph(keep)

print(graph.n_edges, "->", sparse.n_edges, "edges")
print("homophily:", round(metrics.homophily(sparse), 3), "components:", metrics.components(sparse))
```

### Multi-attribute mixing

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

### Fit from a real graph and regenerate

```python
import plekton
from plekton import fit, metrics

observed = plekton.generate_sbm(1_000, 4, p_in=0.05, p_out=0.002, seed=42)
fitted = fit.fit_blockmodel(observed)
replica = plekton.generate_sbm_from_fit(
    fitted["n_nodes"],
    fitted["block_sizes"],
    fitted["b_matrix"],
    theta=fitted["theta"],
    seed=7,
)
report = metrics.evaluate_generation([observed], [replica])
```

### Temporal graphs

```python
from plekton import temporal

events = temporal.generate_temporal_events(
    200, 4, duration=20.0, rate=1.5, homophily=0.8, burstiness=0.4, seed=42,
)
snaps = events.to_snapshot_graph(window_size=5.0)
fitted = temporal.fit_temporal_snapshots(snaps)
replay = temporal.generate_temporal_snapshots_from_fit(fitted, n_steps=4, seed=7)
```

More recipes (cSBM + PyG, SLPA overlapping communities, leakage-free splits, SciPy/NetworkX/PyG interop, discrete diffusion) live in [docs/examples.md](https://github.com/ilias-laoukili/plekton/blob/main/docs/examples.md).

---

## Development Setup

```bash
# Activate repository pre-commit checks
git config core.hooksPath .githooks

# Rust checks
cargo fmt --all -- --check
cargo clippy --workspace --exclude plekton-python --all-targets -- -D warnings
cargo test --workspace --exclude plekton-python

# Python extension & suite (inside a virtualenv with maturin, pytest, ruff, mypy)
maturin develop --release
pytest -q
```

Documentation and references:

- [Documentation site](https://plekton.anamorphlab.com/) — guides, Python API, and Rust API
- [Examples](https://github.com/ilias-laoukili/plekton/blob/main/docs/examples.md) — ready-to-run Python recipes
- [Generative models and scaling](https://github.com/ilias-laoukili/plekton/blob/main/docs/models.md) — definitions, complexities, determinism, and references
- [JSON Schema reference](https://github.com/ilias-laoukili/plekton/blob/main/docs/json-schema.md) — `generate_from_config` input, `plekton.graph/v2`, and `.npz` archives
- [Why I wrote plekton](https://ilias.laoukili.com/en/blog/plekton/) — background and design motivation
- [Contributing & workspace guide](https://github.com/ilias-laoukili/plekton/blob/main/AGENTS.md) — crate layout, build commands, and invariants

## License

Licensed under the [Apache License, Version 2.0](https://github.com/ilias-laoukili/plekton/blob/main/LICENSE).
