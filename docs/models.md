# Generative Graph Models

`plekton` (`crates/plekton-core`) implements static, realistic large-graph, null-model, and temporal graph generators in pure Rust, paired with structural estimation (`plekton-fit`), metrics (`plekton-metrics`), sparsification (`plekton-sparsify`), and an optional small-graph discrete diffusion extra (`plekton.diffusion`). From Python, every static generator returns a `plekton.Graph`: the canonical edges as an `(E, 2)` int64 array (each undirected edge once, `u < v`), plus optional `labels`, `x`, positive `weights`, `edge_attrs`, and `metadata` recording the seed.

## 1. Stochastic Block Model (SBM)

Nodes are partitioned into $K$ communities; each pair of nodes in blocks $(a, b)$ connects independently with probability $B_{ab}$ (either uniform intra/inter probabilities `p_in` / `p_out`, or an arbitrary symmetric $K \times K$ matrix `B` and arbitrary block sizes via `generate_sbm_from_fit`) [1].

Instead of testing all $\binom{N}{2}$ node pairs in $O(N^2)$ time, `plekton` draws geometric skip distances between consecutive edges inside each block pair (Batagelj & Brandes, 2005 [9]), decoding intra-block upper-triangle indices by binary search in $O(\log(N/K))$ and inter-block indices in $O(1)$, for $O(N + E \log N + K^2)$ expected time.

## 2. Degree-Corrected SBM (DC-SBM)

A standard SBM gives every node in a block the same expected degree, which misses the hubs seen in real networks. DC-SBM assigns each node a non-negative activity weight $\theta_i$ (normalized to unit mean within its block), either drawn from a heavy-tailed $\text{Pareto}(\gamma - 1)$ distribution ($\gamma > 2$) or estimated from a real graph via `plekton-fit` [2].

Each edge $(u, v)$ between blocks $(a, b)$ is present independently with exact probability $p_{uv} = \min(1,\, B_{ab}\,\theta_u\,\theta_v)$. Partitioning each block's positive-weight nodes into **dyadic weight buckets** $[2^r, 2^{r+1})$ bounds the rejection ceiling within every bucket pair to at most $4\times$ the true probability (acceptance rate $> 25\%$ on every proposal), giving exact sampling in $O(N + E \log N + K^2 \log^2 N)$ expected time without collapsing to $O(N^2)$ under heavy tails.

Because a probability cannot exceed 1, a graph with drawn weights has slightly fewer edges than asked when the tail is heavy. For an average degree of 10 in 4 blocks, the mean degree is about 8.1 at $\gamma = 2.2$, 9.2 at $\gamma = 2.5$ and 9.8 at $\gamma = 3$ with 1,000 nodes, and 8.5, 9.7 and 10 with 20,000 nodes; single graphs vary more. The matrix $B$ estimated by `fit_blockmodel` allows for this: used with its $\theta$, it gives back the observed number of edges of each block pair on average, except where it would have to exceed 1. A very large hub still comes back smaller, and the other nodes take up the difference: on a star with 99 leaves, the hub has 66 links on average and a leaf 1.3.

## 3. Contextual SBM (cSBM)

Extends SBM / DC-SBM by pairing topology with correlated $F$-dimensional node features so graph neural networks can be stressed across both structural homophily and feature signal-to-noise ratio [3]. Each class $c$ has a centroid vector scaled by $\mu$, and each node receives class-conditional noise (`gaussian`, `uniform`, or `laplacian`), optional correlated covariance via Cholesky factorization, per-node feature label noise (`feat_noise_ratio`), optional triangle closing (`p_triangle`, which adds edges on top of `avg_degree`), and optional component stitching (`ensure_connected`).

With one community every edge is inside it, and `avg_degree` still holds. An `avg_degree` that would need an edge probability above 1 is refused.

## 4. Barabási–Albert (BA)

Builds a scale-free graph by preferential attachment: starting from an initial clique of `m0` nodes, each arriving node connects to `m` distinct existing nodes chosen with probability proportional to their current degree [4].

## 5. Multi-Attribute Mixing Graphs (`mixing_graph`)

Generates graphs that satisfy simultaneous homophily, heterophily, or full category-pair mixing targets across **multiple categorical node attributes at once** (e.g., heterophilous on sex and homophilous on age at the same time):

- **Undirected**: forms joint attribute cells, solves per-block expected ties with Iterative Proportional Fitting (IPF) so every attribute target and degree budget is met simultaneously, respects optional `groups` confinement and `max_degree` caps (including exact matchings when `max_degree = 1`), and optionally rewires edge pairs to match a target global transitivity (`clustering`) without breaking degrees or mixing. A last step repairs most of the degrees still missing; `metadata["unmet_degrees"]` counts the nodes that stay below. In small groups, that step can move a share away from its target: degrees come first. When the targets contradict the degrees, it takes no tie from a pair of categories that has too few of them, and degrees stay missing. For exact degrees without groups or targets, use `null.configuration_model_simple`.
- **Directed**: draws outgoing edges weighted by log-normal node popularity (`popularity_spread`) multiplied by IPF-fitted attribute factors. Each node keeps its out-degree, so a `matrix` row sets how the ties of a category are split, not how many it sends. With several targets or a `matrix`, the fit costs the square of the number of attribute combinations (at most 4,000).
- **Requests**: `mean_degree` is the mean over the nodes that have someone to tie with, and is refused above what the groups and `max_degree` allow. In a `matrix`, a pair left out has share 0, so a category it never names takes no tie; a positive share for a category that no node has is refused.
- **Tie strengths**: optional `(0, 1)` weights drawn on the logit scale with per-attribute homophily bonuses (`strength`).

## 6. BTER — Block Two-Level Erdős–Rényi

Reproduces an arbitrary empirical degree distribution **and** its per-degree mean local clustering profile simultaneously (Seshadhri, Kolda & Pinar, 2012 [17]):

- **Estimation (`plekton.fit.fit_bter`)**: measures exact `degree_counts` and exact per-degree mean local clustering `clustering_by_degree` via degree-oriented Chiba–Nishizeki triangle counting in $O(E^{3/2})$.
- **Generation (`generate_bter`, `generate_bter_from_fit`)**: Phase 1 partitions nodes of degree $d \ge 2$ into homogeneous affinity blocks of size $d_{\min} + 1$ with intra-block ER probability $\rho_k = c_k^{1/3}$ sampled via geometric skips. Phase 2 joins each pair independently with probability $1 - e^{-\theta_u \theta_v}$, with weights $\theta$ solved so that each node's expected number of new edges (pairs already joined in Phase 1 do not count) equals its residual degree $w_u = \max(0, d_u - \mathbb{E}[d_u^{(1)}])$; degree-1 nodes keep $w_u = 1$. Runs in $O(E \log N + I K^2)$ expected time, with $K$ about the number of distinct degrees and $I$ solver passes (typically 5 to 60, more when hardly any other graph has these degrees).
- **Limits**: degrees are met on average, and degrees that no simple graph can have are refused (an odd sum is accepted). When high clustering ties up the low-degree nodes, hubs run out of partners: they then end up below their target and low-degree nodes above theirs. Clustering usually lands above its target, because triangles closed by Phase 2 come on top of $\rho_k$: by 0.00 to 0.04 on eight kinds of 20,000-node graphs, but 0.45 instead of 0.30 on 1,500-node graphs whose largest hub touches a third of the nodes or more.

## 7. Hyperbolic Geometric Graphs ($S^1 / \mathbb{H}^2$)

Implements the exact $S^1$ model isomorphic to random geometric graphs in the hyperbolic plane $\mathbb{H}^2$ (Krioukov et al., 2010 [18]) via `generate_hyperbolic(n_nodes, avg_degree, *, gamma=2.5, temperature=0.3, include_coords=False)`:

- Each node draws an angle $\theta_u \sim \mathcal{U}[0, 2\pi)$ and hidden degree $\kappa_u \sim \text{Pareto}(1, \gamma - 1)$ normalized to mean `avg_degree`.
- Every pair $(u, v)$ connects independently with exact probability $p_{uv} = \bigl(1 + (R\,\Delta\theta_{uv} / (\mu\,\kappa_u\,\kappa_v))^{1/T}\bigr)^{-1}$ where $R = N / (2\pi)$ and $\mu$ is calibrated (Newton steps on $\ln\mu$ inside a bracket) so the expected mean degree equals `avg_degree` at finite $N$. Up to 1024 nodes the sum covers every pair. From 1025 to 4096 it covers the pairs of 1024 pivots (the 128 largest hidden degrees, plus strided nodes weighted by their share of $\sum\kappa$), within about 1–2 % of `avg_degree`. Above, it covers every pair of hidden degrees averaged over uniform angles: the realised mean degree stayed within 1 % of `avg_degree` in 60 graphs of 20,000 nodes and 0.5 % in 20 graphs of 100,000 nodes, sampling noise included. A temperature so high that no representable $\mu$ reaches `avg_degree` (every $p_{uv}$ tends to 1/2) raises `ValueError`.
- Sampling uses an exact `(angular sector × log2-kappa layer)` upper-bound grid with geometric skip rejection sampling (zero truncation approximation). When `include_coords=True`, `graph.x` stores `(radius, angle)` in float32.

## 8. Overlapping Communities — AGM / BIGCLAM

Implements the exact non-negative Affiliation Graph Model (Yang & Leskovec, 2013 [19]) via `generate_agm`, `generate_agm_from_communities` (consuming the exact output of `plekton.fit.overlapping_communities`), and `generate_overlapping_sbm`:

- Each pair connects independently with exact probability $P((u, v) \in E) = 1 - (1 - \varepsilon)\exp(-F_u \cdot F_v)$, sampled sparsely per community via the exact union identity $1 - (1 - \varepsilon)\prod_c \exp(-F_{uc} F_{vc})$ (with geometric skip rejection sampling for large sparse communities) plus an $O(E_{\text{bg}} \log N)$ background pass.
- Dominant community labels `argmax_c F[u, c]` are attached only when every node has at least one positive affiliation; otherwise `labels=None`.

## 9. Degree-Preserving Null Models (`plekton.null`)

- `is_graphical` verifies exact simple-graph graphicability via the Erdős–Gallai theorem in $O(N \log N)$.
- `configuration_model_simple` builds a simple Havel–Hakimi realization and mixes via Maslov–Sneppen double-edge swaps (Maslov & Sneppen, 2002 [13]).
- `rewire_degree_preserving` applies seeded simple-graph Maslov–Sneppen swaps.
- `n_swaps` counts swap attempts per graph. It defaults to 10 per edge and is refused above the larger of $10^8$ and 1,000 per edge.
- `null_distribution` runs Monte Carlo significance tests across Rayon threads (with replica `r` reading stream `r` of `ChaCha8Rng::seed_from_u64(seed)`, so results are bit-identical regardless of `RAYON_NUM_THREADS`), supporting built-in Rust metrics or custom Python callables (stripping edge weights/attributes from both observed and null graphs with a `RuntimeWarning` for apples-to-apples unweighted comparisons).

## 10. Temporal Graph Views (`plekton.temporal`)

Covers three canonical relational views, each with deterministic schema-tagged `.npz` persistence, inter-view conversions, and closed-form / MLE `fit_*` → `generate_*_from_fit` bridges (`fit_coupled_signals`, `fit_temporal_events`, `fit_temporal_snapshots`) to synthesise matching temporal graphs from real dynamic inputs:

1. **`SignalGraph` (`generate_coupled_signals`)**: static `Graph` paired with an `(N, T, n_dims)` autoregressive node signal tensor $X(t+1) = \text{persistence}\cdot X(t) + \text{coupling}\cdot (D^{-1} W) X(t) + \sigma \varepsilon(t)$, plus zero-copy `without_edges()` control view.
2. **`EventGraph` (`generate_temporal_events`)**: continuous-time timestamped interactions with persistent unique `event_ids`, combining optional power-law node activity heterogeneity (`activity_exponent > 2`, Perra et al., 2012 [14]) with a univariate exponential-kernel Hawkes self-exciting process (Hawkes, 1971 [15]) simulated via Ogata's modified thinning (Ogata, 1981 [16]) in $O(1)$ per candidate step (`burstiness` = branching ratio $\eta = \alpha / \beta \in [0, 1)$, `hawkes_decay` = $\beta > 0$). Streams start from a Gamma approximation of their stationary regime, so the requested rate holds from time 0. `fit_temporal_events` keeps the group sizes (`block_sizes`), assumes a stationary stream, and corrects for node rates estimated from the same events (Cox & Reid, 1987 [21]); burstiness stays underestimated when the stream covers only a few relaxation times $1 / (\beta (1 - \eta))$. Rounded times (several events at one instant) are first spread at random over their step; bursts shorter than the step seem to last about as long as it. Supports `slice_time`, `to_snapshot_graph`, and `to_static_graph`.
3. **`SnapshotGraph` (`generate_temporal_snapshots`)**: zero-copy CSR sequence of discrete snapshots from a Markovian edge formation–dissolution dynamic SBM with exact stationary edge probabilities `(p_in, p_out)`, persistence `p_stay`, and optional community drift `label_switch_prob`. `fit_temporal_snapshots` keeps the group sizes (`block_sizes`), and the regenerated groups hold them on average, drift included. Supports `to_event_graph`.

## 11. Small-Graph Discrete Diffusion (`plekton.diffusion`, optional extra)

Behind the optional `plekton[diffusion]` (`torch>=2.0`) extra (leaving `import plekton` strictly `numpy`-only), `DiscreteGraphDiffusion` implements a DiGress-style marginal discrete denoising diffusion model (Vignac et al., 2023 [20]) with a cosine schedule, a lightweight Graph Transformer denoiser in pure PyTorch, variable-size padding up to `max_nodes`, and `weights_only=True` checkpoints (`plekton.diffusion/v1`). `plekton.metrics.evaluate_generation(real, generated)` scores its samples as it would any generator's (KS, Wasserstein-1, uniqueness, novelty).

## Companion Analysis Primitives

`plekton` pairs these generators with structural evaluation and reduction primitives:

- **GNN & structural metrics (`plekton-metrics`)**: degree assortativity [5], edge/node/degree-adjusted homophily and label informativeness (Platonov et al., 2023 [11]), overflow-safe unnormalized and degree-normalized Dirichlet energy, and approximate total effective resistance / Kirchhoff index (Black et al., 2023 [12]).
- **Sparsification (`plekton-sparsify`)**: nullspace-projected Jacobi-PCG weighted approximate effective resistance with convergence diagnostics (the stopping rule follows the weakest link; past a weight ratio of about `1e10`, or `1e8` on large graphs, a wrong resistance is usually reported as not converged), true unbiased reweighted Spielman–Srivastava spectral sparsification (`spectral_sparsify`, independent and with-replacement modes) [6], the Serrano–Boguñá–Vespignani disparity filter (`disparity_filter_mask`, with none / Bonferroni / Benjamini–Hochberg corrections) [10], the shortest-path-preserving metric backbone [7], and score-based selection with `guard="none" | "isolates" | "forest"`.
- **Community detection (`plekton-fit`)**: seeded label propagation, Speaker–Listener Label Propagation (SLPA) for overlapping communities [8], DC-SBM blockmodel fitting, and BTER fitting.

## Guarantees and Trade-offs

- **Zero-copy memory layout** — generators hand canonical edges `(E, 2)`, labels, weights, and features over from Rust without copying, holding 16 bytes per edge; the doubled PyG `edge_index` `(2, 2E)` (32 extra bytes per edge) is materialised only on demand. JSON (`plekton.to_json`) and deterministic binary `.npz` (`Graph.save_npz` / `Graph.from_npz`) exports are opt-in.
- **Honest metrics** — mathematically undefined or threshold-skipped metrics return `None`, never a fabricated `0.0`, with a `metrics_skipped` entry recording the reason (for example, global transitivity is skipped above 20,000 nodes, local clustering above 10,000 nodes, and `total_effective_resistance` short-circuits to `None` on disconnected graphs).
- **Ctrl+C** — the long calls (null models, label propagation, SLPA, `mixing_graph`, `generate_bter`, `fit_temporal_events`, effective resistance, `spectral_sparsify` and the metric backbone) stop on Ctrl+C when made from the main thread, where Python delivers signals. Other native calls run to their end first, and so does any call made from another thread.
- **Simple graphs** — SBM, DC-SBM, cSBM, BA, BTER, Hyperbolic, AGM, and configuration-model generators produce simple undirected graphs (no self-loops, no parallel edges); directed graphs come from `mixing_graph(..., directed=True)`, `EventGraph` / `SignalGraph`, and `plekton-entity`. `plekton.Graph` refuses self-loops, duplicate edges, undirected edges listed in both directions, out-of-range node ids, non-integer edge dtypes, non-positive or non-finite weights, and non-finite (`NaN`/`Inf`) node features.
- **Sparsification guards** — `guard="isolates"` (the default in `select_mask`) restores every non-isolated node's highest-scoring incident edge so no node is left stranded, without preserving connectedness; `guard="forest"` restores a deterministic maximum-score Kruskal spanning forest preserving the exact number of connected components (and may exceed `retention_ratio` when the budget is below `n_nodes - n_components`). Pass `guard="none"` for strict edge-budget comparisons.

## Determinism

Every Rust generator (`sbm`, `csbm`, `ba`, `mixing`, `bter`, `hyperbolic`, `agm`, `overlapping_sbm`, `null`, `temporal`) and both `plekton-fit` detectors (label propagation, SLPA) draw from `rand_chacha::ChaCha8Rng` seeded with `seed_from_u64(seed)` and consumed in a fixed order. The same seed therefore gives the same output. The Python API always passes the seed explicitly: `seed=None` draws one in Python, and generators record it in `metadata["seed"]`, so an unseeded graph can still be regenerated (in Rust, `seed: None` draws OS entropy and is not reproducible). Golden tests pin outputs in `crates/plekton-core/tests/determinism_golden.rs` and `crates/plekton-fit/tests/determinism_golden.rs`, and CI runs them on Linux, macOS, and Windows.

`plekton-sparsify` splits work over two streams of `ChaCha8Rng::seed_from_u64(seed)`: the effective-resistance projection reads stream 0 and edge sampling (`"sampled"` and `spectral_sparsify`) reads stream 1, so one seed given to both never shares draws. `plekton.null.null_distribution` assigns stream `r` to replica `r`, making Rayon-parallel runs bit-identical across thread counts.

`plekton.sweep` derives the seed of each graph from its base seed (`base_seed`, or else the `seed` of the base configuration), the graph's own configuration without its seed, and its replica number: the first 8 bytes of the SHA-256 of their canonical JSON. Adding a value to the grid therefore changes no other entry's seed or graph, and the same entry gets the same seed in every process.

ChaCha8 replaced `SmallRng`, which rand does not promise to be reproducible across platforms or library versions. The goldens do not cover:

- **32-bit targets.** Several draws sample a `usize` range, which rand 0.8 does at the platform's pointer width.
- **Floating point on untested platforms.** Geometric skips, Pareto θ and Gaussian features evaluate transcendental functions, whose results rand notes "vary from platform to platform"; CI covers x86-64 Linux, x86-64 Windows and arm64 macOS, not Linux or Windows on ARM, nor macOS on Intel.
- **Other minor versions of `rand` or `rand_distr`,** which may change sampled values. `Cargo.lock` pins the versions the goldens were frozen with.

## Formal Verification (Verus)

Ten pure-integer discrete kernels shared by `plekton-core`, `plekton-metrics`, `plekton-fit`, and `plekton-sparsify` are isolated in the zero-dependency leaf crate `plekton-kernels` and formally verified for **all** `N` (`∀ N`) using [Verus](https://github.com/verus-lang/verus) (Z3 SMT solver) in `crates/plekton-verus`:

| Module | Production callers | Properties proven `∀ N` (zero `assume` / `admit`) |
|---|---|---|
| `upper_tri` | `plekton-core` (`decode_upper_tri` in geometric skip sampling) | Overflow-free binary search, termination, exact bijection `0..N(N-1)/2 ↔ {(r, c) \| 0 <= r < c < N}` for all `N >= 2` |
| `graphical` | `plekton-core` (`is_graphical` Erdős–Gallai test) | Termination, `u128` overflow freedom, exact equivalence between the `O(N)` suffix-sum + moving-pointer algorithm and the textbook Erdős–Gallai theorem |
| `havel_hakimi` | `plekton-core` (`configuration_model_simple` realization) | Termination, exact degree realization (`∀ v, deg(v) == target[v]`), canonical simple edges (`u < v < N`, no self-loops or duplicates) |
| `swap` | `plekton-core` (`rewire_degree_preserving` Maslov–Sneppen 2-switch) | Degree invariance for all 4 endpoints, no self-loops, no duplicate/parallel edges, canonical ordering |
| `union_find` | `plekton-sparsify` (`Guard::Forest` Kruskal spanning forest), `plekton-metrics` | Acyclicity by strict rank ordering, termination under path halving, exact component-partition preservation under `find`, exact component merging and `n_components` accounting under `union` |
| `components` | `plekton-metrics` (`count_components`) | Exact `DisjointSet` component count bounded by `1 <= c <= N` (`0` for `N = 0`) and exact `N` on edgeless graphs |
| `isolates` | `plekton-sparsify` (`Guard::Isolates`) | Monotonicity (never drops a kept edge) and exact no-new-isolates guarantee (`∀ v, orig_deg(v) > 0 ⇒ kept_deg(v) > 0`) |
| `budget` | `plekton-fit` (`K² <= MAX_MIXING_ENTRIES`), `plekton-sparsify` (`n_nodes * k`) | Exact unbounded-integer `a * b <= max_total` capacity guard (never wraps `usize`) |
| `canonical` | `plekton-core`, `plekton-fit` | Symmetry, ordering (`u <= v`), idempotence, and simple-edge validity over `0..n_nodes` |
| `csr` | `plekton-core` (`SnapshotGraph` CSR offsets) | Overflow-free prefix sum, monotonicity (`offsets[i] <= offsets[j]`), and exact slice lengths (`offsets[i+1] - offsets[i] == counts[i]`) |

**Trusted Computing Base (TCB) & Scope Boundary:**

- **Automated TCB & sync gate**: CI (`.github/workflows/verus.yml` and `.github/workflows/ci.yml`) runs `scripts/verify_verus_sync.py`, which rejects any occurrence of `assume`, `admit`, `external_body`, `external_*_specification`, `unsafe`, `unwrap`, `expect`, `todo`, `unimplemented`, or `panic` in `crates/plekton-verus/src/`, and verifies token-level executable identity between `crates/plekton-verus` and `crates/plekton-kernels`. `plekton-kernels` itself stays zero-dependency on standard stable Rust (MSRV 1.89) and crates.io.
- **What Verus does *not* prove here (and how it is verified instead)**: floating-point (`f64`/`f32`) linear algebra (Cholesky, IPF, Jacobi-PCG effective resistance, Dirichlet energy, Serrano disparity p-values, metric backbone) and probabilistic sampling distributions (SBM, DC-SBM, cSBM, BTER, Hyperbolic, AGM, Hawkes, Markovian snapshots, discrete diffusion). Those implementations are cross-checked against independent mathematical, differential, and statistical oracles (`python/tests/test_mathematical_oracles.py` comparing against `numpy.linalg.pinv`, `scipy.sparse.csgraph`, `networkx`, and closed-form literature expectations), deterministic Rust property tests (`crates/plekton-core/tests/property_invariants.rs`), schema contract tests, cross-OS determinism goldens, and targeted `cargo-mutants` mutation audits.

## Ecosystem Positioning

| Capability | `plekton` | `NetworkX` | `python-igraph` | `graph-tool` | `NetworKit` | `rustworkx` |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Sparse SBM via geometric skips [9] | ✓ ($O(N + E \log N)$) | ✗ ($O(N^2)$) | ✓ ($O(N + E + K^2)$) | ✓ ($O(N + E + K^2)$) | partial (planted partition only) | ✗ ($O(N^2)$) |
| Exact degree-corrected SBM | ✓ ($O(N + E \log N + K^2 \log^2 N)$) | ✗ | ✗ | ✓ | ✗ | ✗ |
| cSBM (correlated features + PyG tensors) | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Multi-attribute IPF `mixing_graph` | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |
| Approximate effective resistance | ✓ | ✗ (exact only) | ✗ | ✗ | ✓ (`SpanningEdgeCentrality`) | ✗ |
| Metric backbone [7] | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ |

NetworKit's Python API generates block structure only through `ClusteredRandomGraphGenerator(n, k, pin, pout)`: one intra- and one inter-cluster probability with uniformly random membership (sampled in $O(N + E)$), not an arbitrary $K \times K$ block matrix. Its `SpanningEdgeCentrality(G, tol).runApproximation()` approximates spanning-edge centrality, which equals each edge's effective resistance on an unweighted graph. NetworKit also ships a broad family of other edge sparsifiers (`networkit.sparsification`) that `plekton` does not.

See [benchmarks/README.md](https://github.com/ilias-laoukili/plekton/blob/main/benchmarks/README.md) and [`benchmarks/bench.py`](https://github.com/ilias-laoukili/plekton/blob/main/benchmarks/bench.py) for reproducible throughput and peak-memory benchmarks.

## References

[1] P. W. Holland, K. B. Laskey, and S. Leinhardt. “Stochastic blockmodels: First steps.” *Social Networks*, 5(2), 109–137, 1983. [DOI](https://doi.org/10.1016/0378-8733(83)90021-7).

[2] B. Karrer and M. E. J. Newman. “Stochastic blockmodels and community structure in networks.” *Physical Review E*, 83(1), 016107, 2011. [DOI](https://doi.org/10.1103/PhysRevE.83.016107).

[3] Y. Deshpande, S. Sen, A. Montanari, and E. Mossel. “Contextual Stochastic Block Models.” *Advances in Neural Information Processing Systems*, volume 31, 2018. [URL](https://proceedings.neurips.cc/paper/2018/hash/08fc80de8121419136e443a70489c123-Abstract.html).

[4] A.-L. Barabási and R. Albert. “Emergence of Scaling in Random Networks.” *Science*, 286(5439), 509–512, 1999. [DOI](https://doi.org/10.1126/science.286.5439.509).

[5] M. E. J. Newman. “Assortative Mixing in Networks.” *Physical Review Letters*, 89(20), 208701, 2002. [DOI](https://doi.org/10.1103/PhysRevLett.89.208701).

[6] D. A. Spielman and N. Srivastava. “Graph Sparsification by Effective Resistances.” *SIAM Journal on Computing*, 40(6), 1913–1926, 2011. [DOI](https://doi.org/10.1137/080734029).

[7] T. Simas, R. B. Correia, and L. M. Rocha. “The distance backbone of complex networks.” *Journal of Complex Networks*, 9(6), cnab021, 2021. [DOI](https://doi.org/10.1093/comnet/cnab021).

[8] J. Xie, B. K. Szymanski, and X. Liu. “SLPA: Uncovering Overlapping Communities in Social Networks via a Speaker-Listener Interaction Dynamic Process.” *Proceedings of the 11th IEEE International Conference on Data Mining Workshops (ICDMW)*, 344–349, 2011. [DOI](https://doi.org/10.1109/ICDMW.2011.154).

[9] V. Batagelj and U. Brandes. “Efficient generation of large random networks.” *Physical Review E*, 71(3), 036113, 2005. [DOI](https://doi.org/10.1103/PhysRevE.71.036113).

[10] M. Á. Serrano, M. Boguñá, and A. Vespignani. “Extracting the multiscale backbone of complex weighted networks.” *Proceedings of the National Academy of Sciences*, 106(16), 6483–6488, 2009. [DOI](https://doi.org/10.1073/pnas.0808904106).

[11] O. Platonov, D. Kuznedelev, A. Babenko, and L. Prokhorenkova. “Characterizing Graph Datasets for Node Classification: Homophily-Heterophily Dichotomy and Beyond.” *Advances in Neural Information Processing Systems*, volume 36, 2023. [DOI](https://doi.org/10.52202/075280-0025).

[12] M. Black, Z. Wan, A. Nayyeri, and Y. Wang. “Understanding Oversquashing in GNNs through the Lens of Effective Resistance.” *Proceedings of the 40th International Conference on Machine Learning (ICML)*, PMLR 202, 2528–2554, 2023. [URL](https://proceedings.mlr.press/v202/black23a.html).

[13] S. Maslov and K. Sneppen. “Specificity and Stability in Topology of Protein Networks.” *Science*, 296(5569), 910–913, 2002. [DOI](https://doi.org/10.1126/science.1065103).

[14] N. Perra, B. Gonçalves, R. Pastor-Satorras, and A. Vespignani. “Activity driven modeling of time varying networks.” *Scientific Reports*, 2, 469, 2012. [DOI](https://doi.org/10.1038/srep00469).

[15] A. G. Hawkes. “Spectra of some self-exciting and mutually exciting point processes.” *Biometrika*, 58(1), 83–90, 1971. [DOI](https://doi.org/10.1093/biomet/58.1.83).

[16] Y. Ogata. “On Lewis' simulation method for point processes.” *IEEE Transactions on Information Theory*, 27(1), 23–31, 1981. [DOI](https://doi.org/10.1109/TIT.1981.1056305).

[17] C. Seshadhri, T. G. Kolda, and A. Pinar. “Community structure and scale-free collections of Erdős-Rényi graphs.” *Physical Review E*, 85(5), 056109, 2012. [DOI](https://doi.org/10.1103/PhysRevE.85.056109).

[18] D. Krioukov, F. Papadopoulos, M. Kitsak, A. Vahdat, and M. Boguñá. “Hyperbolic geometry of complex networks.” *Physical Review E*, 82(3), 036106, 2010. [DOI](https://doi.org/10.1103/PhysRevE.82.036106).

[19] J. Yang and J. Leskovec. “Overlapping community detection at scale: a nonnegative matrix factorization approach.” *Proceedings of the Sixth ACM International Conference on Web Search and Data Mining (WSDM)*, 587–596, 2013. [DOI](https://doi.org/10.1145/2433396.2433471).

[20] C. Vignac, I. Krawczuk, A. Siraudin, B. Wang, V. Cevher, and P. Frossard. “DiGress: Discrete Denoising diffusion for graph generation.” *International Conference on Learning Representations (ICLR)*, 2023. [URL](https://openreview.net/forum?id=UaAD-Nu86WX).

[21] D. R. Cox and N. Reid. “Parameter Orthogonality and Approximate Conditional Inference.” *Journal of the Royal Statistical Society: Series B*, 49(1), 1–18, 1987. [DOI](https://doi.org/10.1111/j.2517-6161.1987.tb01422.x).
