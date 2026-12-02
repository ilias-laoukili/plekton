// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Approximate effective-resistance edge scores (Spielman-Srivastava).
//!
//! Effective resistance `R_eff(u, v)` measures the "electrical distance" between
//! two nodes: bridge / bottleneck edges have **high** resistance, redundant
//! edges (many alternative paths) have **low** resistance.
//!
//! ## Method
//!
//! Rather than the `O(n³)` exact Laplacian pseudoinverse, this uses the
//! Johnson-Lindenstrauss projection of Spielman & Srivastava (2011):
//!
//! 1. Draw a random Gaussian matrix `R` (m × k), scaled by `1/√k`.
//! 2. Project through the signed incidence matrix `B`: `Y = B · R` (n × k).
//! 3. Solve `L · Z = Y` for each of the `k` columns (`L` = graph Laplacian),
//!    giving `Z = L⁺ · B · R`.
//! 4. `R_eff(u, v) ≈ ‖Z[u] − Z[v]‖²`.
//!
//! The `k` linear systems are solved with a **dependency-free conjugate-gradient
//! solver** operating directly on the Laplacian via adjacency-list matrix-vector
//! products (`(L x)[i] = deg(i)·x[i] − Σ_{j∈N(i)} x[j]`), so this crate needs no
//! sparse-linear-algebra dependency. A small regularisation (`+1e-6·I`) makes the
//! Laplacian positive-definite so CG converges on connected and disconnected
//! graphs alike.
//!
//! ## Cost
//!
//! `k = round(24·ln n / ε²)` projected columns (at least 1, capped by
//! `max_dim`), streamed in batches of at most 64 columns and solved by at most
//! `max_cg_iters` iterations of unpreconditioned conjugate gradient costing
//! `O(n + m)` apiece: `O(k · max_cg_iters · (n + m))` time in the worst case,
//! and `O(n · min(k, 64))` `f64` of memory for the active batch plus per-thread
//! CG scratch. The near-linear running time of Spielman and Srivastava relies
//! on a near-linear-time Laplacian solver, which this crate does not have.
//!
//! ## Determinism
//!
//! The Gaussian draws use a seeded [`ChaCha8Rng`] in column-major edge order,
//! so results are reproducible across platforms for a given seed. They come
//! from stream 0, the default, of `ChaCha8Rng::seed_from_u64(seed)`; weighted
//! sampling ([`crate::Strategy::Sampled`]) reads stream 1 of the same
//! construction, so one seed given to both never makes the sampling re-read
//! these draws. As with any sampling method, another seed (or another
//! implementation of the method) gives different scores, each approximating the
//! same `R_eff` within the JL error bound.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;

use crate::SparsifyError;

/// Regularisation added to the Laplacian diagonal so CG converges even when the
/// graph is disconnected (the Laplacian is otherwise singular on each component).
const LAPLACIAN_REGULARISATION: f64 = 1e-6;

/// Lower bound applied to returned resistances (avoids exact zeros from noise).
const RESISTANCE_FLOOR: f64 = 1e-10;

/// Number of JL projection columns processed per streaming batch.
///
/// Keeps projection memory `O(n_nodes × 64)` regardless of `k` while still
/// exposing enough independent CG solves per batch to saturate rayon workers.
const STREAM_BATCH_COLS: usize = 64;

/// Maximum `n_nodes × batch_cols` entries allowed in an active streaming batch (~2 GB for `f64`).
///
/// Checked before allocation so OS memory overcommit cannot OOM-kill the process;
/// pass `max_dim` to stay under budget on very large graphs.
pub const MAX_PROJECTION_ENTRIES: usize = 250_000_000;

/// Hard ceiling on the JL projection dimension `k` to reject vanishing `epsilon`.
pub const MAX_PROJECTION_COLS: usize = 1_000_000;

/// Configuration for [`approx_er_scores`].
#[derive(Debug, Clone, Copy)]
pub struct ApproxErConfig {
    /// JL approximation error `ε`, a finite number `> 0`. Smaller is more
    /// accurate but uses more projections (`k = 24·ln(n)/ε²`). Default `0.3`.
    pub epsilon: f64,
    /// RNG seed for the Gaussian projection.
    pub seed: u64,
    /// Maximum conjugate-gradient iterations per column solve. Default `500`.
    pub max_cg_iters: usize,
    /// CG convergence tolerance on the residual L2 norm. Default `1e-6`.
    pub cg_tol: f64,
    /// Optional cap on the JL dimension `k`. `None` uses the formula's `k`
    /// unchanged; `Some(cap)` bounds `k ≤ cap` so the method stays
    /// tractable on large subgraphs (identical behaviour when the formula's `k`
    /// is already `≤ cap`, e.g. on small graphs and tests).
    pub max_dim: Option<usize>,
}

impl Default for ApproxErConfig {
    fn default() -> Self {
        Self {
            epsilon: 0.3,
            seed: 42,
            max_cg_iters: 500,
            cg_tol: 1e-6,
            max_dim: None,
        }
    }
}

/// The JL projection dimension `k = max(round(24·ln(max(n,2))/ε²), 1)`, capped
/// by `max_dim` when set.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "k is a small positive count; the formula is inherently floating-point"
)]
fn jl_dimension(n_nodes: usize, config: &ApproxErConfig) -> usize {
    let ln_n = (n_nodes.max(2) as f64).ln();
    let raw = (24.0 * ln_n / (config.epsilon * config.epsilon)).round() as usize;
    let k = raw.max(1);
    config.max_dim.map_or(k, |cap| k.min(cap.max(1)))
}

/// Compute approximate effective-resistance scores for every edge.
///
/// Returns a `Vec<f64>` aligned with `edges`; higher values indicate more
/// critical (bridge-like) edges. Self-loops score `0.0`. An empty graph returns
/// a zero-filled vector of the right length.
///
/// See the [module docs](self) for the algorithm and complexity.
///
/// # Errors
/// - [`SparsifyError::InvalidEpsilon`] if `config.epsilon` is not a finite
///   number `> 0` (checked before anything else, whatever `max_dim` is).
/// - [`SparsifyError::ProjectionTooLarge`] if the `n_nodes × k` projection
///   overflows or cannot be allocated — `k` grows as `1/ε²`, so a vanishing
///   `epsilon` without a `max_dim` cap gets here instead of aborting.
pub fn approx_er_scores(
    n_nodes: usize,
    edges: &[(usize, usize)],
    config: &ApproxErConfig,
) -> Result<Vec<f64>, SparsifyError> {
    // `ε = 0` would drive `k` to `usize::MAX` and overflow the projection
    // buffer; NaN and ±∞ would silently collapse `k` to 1. None is an error bound.
    if config.epsilon <= 0.0 || !config.epsilon.is_finite() {
        return Err(SparsifyError::InvalidEpsilon(config.epsilon));
    }
    if !config.cg_tol.is_finite() || config.cg_tol < 0.0 {
        return Err(SparsifyError::InvalidTolerance(config.cg_tol));
    }
    crate::check_edge_bounds(n_nodes, edges)?;

    let n_edges = edges.len();
    if n_edges == 0 || n_nodes == 0 {
        return Ok(vec![0.0; n_edges]);
    }

    // Adjacency (for Laplacian mat-vec) and degrees, ignoring self-loops.
    let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    let mut degree: Vec<f64> = vec![0.0; n_nodes];
    for &(u, v) in edges {
        if u != v {
            neighbours[u].push(v);
            neighbours[v].push(u);
            degree[u] += 1.0;
            degree[v] += 1.0;
        }
    }

    let k = jl_dimension(n_nodes, config);
    let too_large = || SparsifyError::ProjectionTooLarge { n_nodes, k };
    if k > MAX_PROJECTION_COLS || n_nodes.checked_mul(k).is_none() {
        return Err(too_large());
    }
    let batch_cap = k.min(STREAM_BATCH_COLS);
    let batch_entries = n_nodes.checked_mul(batch_cap).ok_or_else(too_large)?;
    if batch_entries > MAX_PROJECTION_ENTRIES {
        return Err(too_large());
    }

    let mut batch: Vec<f64> = Vec::new();
    batch
        .try_reserve_exact(batch_entries)
        .map_err(|_| too_large())?;
    batch.resize(batch_entries, 0.0);

    #[allow(
        clippy::cast_precision_loss,
        reason = "k <= MAX_PROJECTION_COLS; 1/sqrt(k) scale is inherently floating-point"
    )]
    let scale = 1.0 / (k as f64).sqrt();
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let mut scores = vec![0.0_f64; n_edges];

    let mut start = 0usize;
    while start < k {
        let cols = (k - start).min(batch_cap);
        let active = &mut batch[..cols * n_nodes];
        active.fill(0.0);

        // Draw one column at a time from stream 0 so memory stays O(n * batch_cap).
        for col in 0..cols {
            let base = col * n_nodes;
            for &(u, v) in edges {
                if u == v {
                    continue;
                }
                let gaussian: f64 = StandardNormal.sample(&mut rng);
                let value = gaussian * scale;
                active[base + u] += value;
                active[base + v] -= value;
            }
        }

        // Solve L_reg · z_j = y_j in place for each column in this batch (parallel),
        // reusing per-thread scratch vectors so CG never allocates 4×N per column.
        active.par_chunks_mut(n_nodes).for_each_init(
            || CgScratch::new(n_nodes),
            |scratch, column| {
                conjugate_gradient_into(
                    &neighbours,
                    &degree,
                    column,
                    config.max_cg_iters,
                    config.cg_tol,
                    scratch,
                );
            },
        );

        // Accumulate ‖Z[u] − Z[v]‖² across this batch's columns.
        #[allow(
            clippy::suboptimal_flops,
            reason = "plain mul+add (no FMA) keeps approx_er golden bit-identical across targets"
        )]
        scores
            .par_iter_mut()
            .zip(edges.par_iter())
            .for_each(|(acc, &(u, v))| {
                if u == v {
                    return;
                }
                let mut batch_sum = 0.0_f64;
                for col in 0..cols {
                    let base = col * n_nodes;
                    let delta = active[base + u] - active[base + v];
                    batch_sum += delta * delta;
                }
                *acc += batch_sum;
            });

        start += cols;
    }

    for (score, &(u, v)) in scores.iter_mut().zip(edges.iter()) {
        if u != v {
            *score = score.max(RESISTANCE_FLOOR);
        }
    }
    Ok(scores)
}

/// Per-thread scratch buffers for [`conjugate_gradient_into`].
struct CgScratch {
    x: Vec<f64>,
    residual: Vec<f64>,
    direction: Vec<f64>,
    ap: Vec<f64>,
}

impl CgScratch {
    fn new(n: usize) -> Self {
        Self {
            x: vec![0.0; n],
            residual: vec![0.0; n],
            direction: vec![0.0; n],
            ap: vec![0.0; n],
        }
    }
}

/// Solve `(L + reg·I) x = b` by conjugate gradient, writing `x` back into `b`.
///
/// The Laplacian is applied matrix-free: `(L x)[i] = deg(i)·x[i] − Σ_{j∈N(i)} x[j]`.
/// Iterates until the residual norm drops below `tol` or `max_iters` is reached.
#[allow(
    clippy::suboptimal_flops,
    reason = "plain mul+add (no FMA) keeps CG rounding identical across platforms"
)]
fn conjugate_gradient_into(
    neighbours: &[Vec<usize>],
    degree: &[f64],
    b: &mut [f64],
    max_iters: usize,
    tol: f64,
    scratch: &mut CgScratch,
) {
    let n = b.len();
    let matvec = |x: &[f64], out: &mut [f64]| {
        for i in 0..n {
            let neighbour_sum: f64 = neighbours[i].iter().map(|&j| x[j]).sum();
            out[i] = (degree[i] + LAPLACIAN_REGULARISATION) * x[i] - neighbour_sum;
        }
    };
    let dot = |a: &[f64], c: &[f64]| -> f64 { a.iter().zip(c).map(|(x, y)| x * y).sum() };

    scratch.x.fill(0.0);
    scratch.residual.copy_from_slice(b); // r = b − A·0
    scratch.direction.copy_from_slice(b);
    let mut rs_old = dot(&scratch.residual, &scratch.residual);

    for _ in 0..max_iters {
        if rs_old.sqrt() < tol {
            break;
        }
        matvec(&scratch.direction, &mut scratch.ap);
        let denom = dot(&scratch.direction, &scratch.ap);
        if denom.abs() < f64::MIN_POSITIVE {
            break;
        }
        let alpha = rs_old / denom;
        for i in 0..n {
            scratch.x[i] += alpha * scratch.direction[i];
            scratch.residual[i] -= alpha * scratch.ap[i];
        }
        let rs_new = dot(&scratch.residual, &scratch.residual);
        let beta = rs_new / rs_old;
        for i in 0..n {
            scratch.direction[i] = scratch.residual[i] + beta * scratch.direction[i];
        }
        rs_old = rs_new;
    }

    b.copy_from_slice(&scratch.x);
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::float_cmp,
    reason = "unwrap/float compares keep test assertions terse"
)]
mod tests {
    use super::*;

    #[test]
    fn empty_graph_returns_zeros() {
        let scores = approx_er_scores(0, &[], &ApproxErConfig::default()).unwrap();
        assert_eq!(scores, [] as [f64; 0]);
        let scores = approx_er_scores(3, &[], &ApproxErConfig::default()).unwrap();
        assert_eq!(scores, [] as [f64; 0]);
    }

    #[test]
    fn invalid_epsilon_is_rejected() {
        // ε = 0 used to overflow the projection and abort the process; NaN and
        // ±∞ silently collapsed k to 1. All are refused, even with a max_dim cap
        // and on an edgeless graph.
        let edges = [(0, 1), (1, 2)];
        for bad in [0.0, -0.3, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for (n_nodes, graph) in [(3, &edges[..]), (3, &[][..])] {
                for max_dim in [None, Some(8)] {
                    let config = ApproxErConfig {
                        epsilon: bad,
                        max_dim,
                        ..ApproxErConfig::default()
                    };
                    let err = approx_er_scores(n_nodes, graph, &config).unwrap_err();
                    assert!(
                        matches!(err, SparsifyError::InvalidEpsilon(e) if e.to_bits() == bad.to_bits()),
                        "epsilon {bad} gave {err:?}",
                    );
                }
            }
        }
    }

    #[test]
    fn vanishing_epsilon_errors_instead_of_overflowing() {
        // 24·ln(3)/ε² saturates k at usize::MAX, so n × k overflows: a typed
        // error, not a panic. (A merely small ε that still fits would request a
        // real, huge allocation — never exercise that in a test.)
        let config = ApproxErConfig {
            epsilon: 1e-10,
            ..ApproxErConfig::default()
        };
        assert_eq!(jl_dimension(3, &config), usize::MAX);
        let err = approx_er_scores(3, &[(0, 1), (1, 2)], &config).unwrap_err();
        assert_eq!(
            err,
            SparsifyError::ProjectionTooLarge {
                n_nodes: 3,
                k: usize::MAX
            }
        );
        // A one-node graph does not overflow the multiplication, but k entries of
        // f64 still exceed what a Vec can hold.
        let err = approx_er_scores(1, &[(0, 0)], &config).unwrap_err();
        assert!(matches!(err, SparsifyError::ProjectionTooLarge { .. }));
    }

    #[test]
    fn bridge_has_higher_resistance_than_triangle_edge() {
        // Two triangles {0,1,2} and {3,4,5} joined by a single bridge (2,3).
        // The bridge is the only path between the halves → highest resistance.
        let edges = [
            (0, 1),
            (0, 2),
            (1, 2),
            (2, 3), // bridge
            (3, 4),
            (3, 5),
            (4, 5),
        ];
        let config = ApproxErConfig {
            epsilon: 0.1,
            seed: 1,
            ..ApproxErConfig::default()
        };
        let scores = approx_er_scores(6, &edges, &config).unwrap();
        let bridge = scores[3];
        let triangle_max = scores
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != 3)
            .map(|(_, &s)| s)
            .fold(0.0_f64, f64::max);
        assert!(
            bridge > triangle_max,
            "bridge {bridge} should exceed triangle max {triangle_max}",
        );
    }

    #[test]
    fn deterministic_per_seed() {
        let edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)];
        let config = ApproxErConfig {
            seed: 99,
            ..ApproxErConfig::default()
        };
        let a = approx_er_scores(4, &edges, &config).unwrap();
        let b = approx_er_scores(4, &edges, &config).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn scores_are_unchanged_by_the_sampling_stream() {
        // Re-frozen deliberately when approx_er_scores moved to column-major
        // streaming batches (O(n * 64) memory instead of O(n * k)). The
        // projection still reads stream 0 exclusively, keeping stream 1 free
        // for Strategy::Sampled.
        let edges = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)];
        let cases: [(u64, usize, [u64; 7]); 2] = [
            (
                1,
                8,
                [
                    0x3ff1_7013_5b46_28a2,
                    0x3fec_b533_36f7_46c5,
                    0x3ff1_708d_1910_dfd5,
                    0x4000_dccf_4a89_a05e,
                    0x3fd5_9164_51a9_cf24,
                    0x3fed_f6f5_ca2f_4162,
                    0x3fe2_ab92_ff46_8513,
                ],
            ),
            (
                7,
                4,
                [
                    0x3fdc_5b90_91aa_ea30,
                    0x3fdb_4e90_d7a6_a1d8,
                    0x3fd8_a082_b98e_0518,
                    0x3fe7_0e2b_6c82_56d5,
                    0x3fca_a194_a471_d0e3,
                    0x3fd0_f0bf_4037_a5c5,
                    0x3fdb_058d_f924_2460,
                ],
            ),
        ];
        for (seed, max_dim, want) in cases {
            let config = ApproxErConfig {
                epsilon: 0.3,
                seed,
                max_dim: Some(max_dim),
                ..ApproxErConfig::default()
            };
            let got: Vec<u64> = approx_er_scores(6, &edges, &config)
                .unwrap()
                .iter()
                .map(|score| score.to_bits())
                .collect();
            assert_eq!(got, want, "seed {seed}, max_dim {max_dim}");
        }
    }

    #[test]
    fn max_dim_caps_projection() {
        // With max_dim=4, k is capped regardless of the epsilon-driven formula.
        let config = ApproxErConfig {
            epsilon: 0.05, // formula would give a large k
            max_dim: Some(4),
            ..ApproxErConfig::default()
        };
        assert_eq!(jl_dimension(1000, &config), 4);
    }

    #[test]
    fn multi_batch_streaming_preserves_determinism_and_bridge_ranking() {
        // k = 256 spans four streaming batches (64 × 4).
        let edges = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)];
        let config = ApproxErConfig {
            epsilon: 0.1,
            seed: 1,
            max_dim: Some(256),
            ..ApproxErConfig::default()
        };
        let a = approx_er_scores(6, &edges, &config).unwrap();
        let b = approx_er_scores(6, &edges, &config).unwrap();
        assert_eq!(a, b);
        let bridge = a[3];
        let triangle_max = a
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != 3)
            .map(|(_, &s)| s)
            .fold(0.0_f64, f64::max);
        assert!(bridge > triangle_max);
    }
}
