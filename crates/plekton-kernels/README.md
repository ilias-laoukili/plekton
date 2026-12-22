# plekton-kernels

Zero-dependency pure-Rust discrete graph kernels formally verified for all `N` (`∀ N`) with [Verus](https://github.com/verus-lang/verus) (Z3) in `crates/plekton-verus` (zero `assume`, zero `admit`, zero `external_body`, zero `unsafe`).

## Verified Modules (10)

- `upper_tri` — `encode_upper_tri` / `decode_upper_tri`: exact bijection between `{0, ..., N(N-1)/2 - 1}` and `{(r, c) | 0 <= r < c < N}` for all `N >= 2`, overflow-free and terminating.
- `graphical` — `is_graphical_sorted_desc`: exact `O(N)` suffix-sum + monotone-pointer Erdős–Gallai graphicability test proven equivalent to the textbook Erdős–Gallai inequalities for all `N`.
- `havel_hakimi` — `havel_hakimi_realize`: constructive simple-graph realization proven to terminate, preserve exact requested degrees, and emit strictly canonical (`u < v < N`) simple edges without duplicates or self-loops.
- `swap` — `try_double_edge_swap`: Maslov–Sneppen 2-switch candidate check proven to preserve all endpoint degrees, simplicity, and canonicality (`u < v < N`, no self-loops, no parallel edges).
- `union_find` — `DisjointSet`: union-find forest (`Guard::Forest`) with proven acyclicity, termination under path halving, component-partition preservation under `find`, and exact component merging + `n_components` accounting under `union`.
- `components` — `count_components_uf`: connected-component counting via `DisjointSet` proven to bound `1 <= c <= N` (and `0` for `N = 0`) and return exact `N` on edgeless graphs.
- `isolates` — `apply_isolates_guard`: sparsification `Guard::Isolates` proven monotone (never drops an already kept edge) and guaranteed to leave every originally non-isolated node with at least one retained incident edge.
- `budget` — `check_product_budget` / `check_quadratic_budget`: overflow-free capacity projections proven exact in unbounded integer arithmetic `ℤ`.
- `canonical` — `canon_edge`, `is_valid_simple_edge`, `canon_simple_edge`: symmetry, ordering, idempotence, and simple-edge validity over `0..n_nodes`.
- `csr` — `build_csr_offsets`: overflow-free CSR prefix sums with proven monotonicity and exact slice lengths.

## Guarantee Boundary

This crate compiles with standard stable Rust (MSRV 1.89) and zero dependencies. The formal proofs live in `crates/plekton-verus`, and CI (`verus.yml`) enforces both Z3 verification (`0 errors`), zero TCB escape hatches, and token-level identity between the verified executable bodies and this crate.
