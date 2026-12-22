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
//! The `k` linear systems are solved with a **dependency-free nullspace-projected
//! Jacobi-preconditioned conjugate-gradient solver** (`M⁻¹ = P · D_w⁻¹ · P`,
//! `O(n)` memory, zero ridge bias) operating directly on the weighted Laplacian
//! via adjacency-list matrix-vector products
//! (`(L_w x)[i] = d_w(i)·x[i] − Σ_{j∈N(i)} w_{ij}·x[j]`), where `P` projects
//! orthogonally onto `range(L_w)` by subtracting each connected component's mean.
//! Because no global ridge shift is added, every connected component is solved
//! independently to its exact pseudoinverse `L_w⁺`, preserving scale equivariance
//! across arbitrary weight dynamic ranges.
//!
//! ## Cost
//!
//! `k = round(24·ln n / ε²)` projected columns (at least 1, capped by
//! `max_dim`), streamed in batches of at most 64 columns and solved by at most
//! `max_cg_iters` iterations of Jacobi-preconditioned conjugate gradient costing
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

use std::sync::atomic::{AtomicUsize, Ordering};

use plekton_metrics::count_to_f64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;

use crate::SparsifyError;

/// Relative lower-bound factor applied to returned resistances (`factor / max_degree`),
/// preventing exact zeros from JL noise while preserving exact scale equivariance
/// (by Gershgorin's theorem every true `R_eff(e) >= 1 / max_degree`).
const RESISTANCE_FLOOR_FACTOR: f64 = 1e-12;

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

/// Convergence diagnostics from the Jacobi-preconditioned conjugate-gradient
/// solves inside [`approx_er_scores_weighted`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ApproxErDiagnostics {
    /// `true` iff every projected column solve met the relative residual
    /// tolerance `‖r_k‖₂ ≤ cg_tol · ‖b‖₂` within `max_cg_iters`.
    pub converged: bool,
    /// Number of projected column solves that reached `max_cg_iters` without
    /// satisfying the relative tolerance.
    pub unconverged_cols: usize,
    /// Largest CG iteration count reached by any column solve.
    pub max_iters_reached: usize,
    /// Actual Johnson–Lindenstrauss projection dimension `k` used.
    pub projection_dim: usize,
}

/// Output of [`approx_er_scores_weighted`], pairing per-edge resistance
/// estimates with total effective resistance and PCG convergence diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct ApproxErOutput {
    /// Per-edge approximate effective resistance, aligned with the input `edges`.
    pub scores: Vec<f64>,
    /// Approximate total effective resistance (Kirchhoff index)
    /// `R_tot = Σ_{u < v} R_eff(u, v) = n · tr(L_w^+)`, or `None` when the graph
    /// has fewer than 2 nodes or is disconnected (where `R_tot = ∞`).
    pub total_effective_resistance: Option<f64>,
    /// Convergence diagnostics for the Jacobi-preconditioned CG solves.
    pub diagnostics: ApproxErDiagnostics,
}

/// Compute approximate effective-resistance scores for every edge (unweighted).
///
/// Convenience wrapper around [`approx_er_scores_weighted`] returning only the
/// score vector.
///
/// # Errors
/// See [`approx_er_scores_weighted`].
pub fn approx_er_scores(
    n_nodes: usize,
    edges: &[(usize, usize)],
    config: &ApproxErConfig,
) -> Result<Vec<f64>, SparsifyError> {
    approx_er_scores_weighted(n_nodes, edges, None, config).map(|out| out.scores)
}

/// Compute approximate effective-resistance scores with optional positive edge
/// weights, total effective resistance, and Jacobi-preconditioned CG
/// convergence diagnostics.
///
/// When `weights` is `Some(w)`, the weighted Laplacian `L_w = D_w - W` and
/// weighted incidence `B_w` (scaling each edge contribution by `√w_e`) are used,
/// so `R_eff(u, v) = (e_u - e_v)^T L_w^+ (e_u - e_v)` is the electrical
/// resistance with edge conductances `w_e`.
///
/// # Errors
/// - [`SparsifyError::InvalidEpsilon`] if `config.epsilon` is not finite and `> 0`.
/// - [`SparsifyError::InvalidTolerance`] if `config.cg_tol` is not finite and `>= 0`.
/// - [`SparsifyError::WeightsLengthMismatch`] or [`SparsifyError::InvalidWeight`] if
///   `weights` is supplied with wrong length or non-finite / non-positive entries.
/// - [`SparsifyError::EdgeOutOfRange`] if any edge endpoint is `>= n_nodes`.
/// - [`SparsifyError::ProjectionTooLarge`] if the `n_nodes × k` projection
///   cannot be allocated.
pub fn approx_er_scores_weighted(
    n_nodes: usize,
    edges: &[(usize, usize)],
    weights: Option<&[f64]>,
    config: &ApproxErConfig,
) -> Result<ApproxErOutput, SparsifyError> {
    validate_er_inputs(n_nodes, edges, weights, config)?;

    let n_edges = edges.len();
    if n_edges == 0 || n_nodes == 0 {
        return Ok(ApproxErOutput {
            scores: vec![0.0; n_edges],
            total_effective_resistance: None,
            diagnostics: ApproxErDiagnostics {
                converged: true,
                unconverged_cols: 0,
                max_iters_reached: 0,
                projection_dim: 0,
            },
        });
    }

    let (weight_scale, scaled_weights) = scale_positive_weights(edges, weights);

    let lap = build_weighted_laplacian(n_nodes, edges, scaled_weights.as_deref());
    let k = jl_dimension(n_nodes, config);
    let (batch_cap, mut batch) = allocate_streaming_batch(n_nodes, k)?;

    #[allow(
        clippy::cast_precision_loss,
        reason = "k <= MAX_PROJECTION_COLS; 1/sqrt(k) scale is inherently floating-point"
    )]
    let scale = 1.0 / (k as f64).sqrt();
    let sqrt_weights: Option<Vec<f64>> = scaled_weights
        .as_deref()
        .map(|ws| ws.iter().map(|w| w.sqrt()).collect());
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let mut scores = vec![0.0_f64; n_edges];
    let is_connected =
        n_nodes >= 2 && lap.comp_offsets.len() == 2 && lap.comp_members.len() == n_nodes;
    let mut trace_acc = 0.0_f64;
    let unconverged_cols = AtomicUsize::new(0);
    let max_iters_reached = AtomicUsize::new(0);

    let mut start = 0usize;
    while start < k {
        let cols = (k - start).min(batch_cap);
        let active = &mut batch[..cols * n_nodes];
        fill_projection_batch(
            active,
            n_nodes,
            cols,
            edges,
            sqrt_weights.as_deref(),
            scale,
            &mut rng,
        );

        active.par_chunks_mut(n_nodes).for_each_init(
            || CgScratch::new(n_nodes),
            |scratch, column| {
                let (iters, converged) =
                    pcg_jacobi_into(&lap, column, config.max_cg_iters, config.cg_tol, scratch);
                if !converged {
                    unconverged_cols.fetch_add(1, Ordering::Relaxed);
                }
                max_iters_reached.fetch_max(iters, Ordering::Relaxed);
            },
        );

        if is_connected {
            trace_acc += accumulate_centered_trace(active, n_nodes, cols);
        }
        accumulate_edge_scores(&mut scores, edges, active, n_nodes, cols);
        start += cols;
    }

    for (score, &(u, v)) in scores.iter_mut().zip(edges.iter()) {
        if u != v {
            let unscaled = score.max(lap.resistance_floor);
            *score = weight_scale.map_or(unscaled, |m| {
                let res = unscaled / m;
                if res > 0.0 {
                    res
                } else {
                    f64::MIN_POSITIVE
                }
            });
        }
    }
    let unconverged = unconverged_cols.into_inner();
    let total_effective_resistance = is_connected.then(|| {
        let raw = count_to_f64(n_nodes) * trace_acc;
        weight_scale.map_or(raw, |m| raw / m)
    });
    Ok(ApproxErOutput {
        scores,
        total_effective_resistance,
        diagnostics: ApproxErDiagnostics {
            converged: unconverged == 0,
            unconverged_cols: unconverged,
            max_iters_reached: max_iters_reached.into_inner(),
            projection_dim: k,
        },
    })
}

fn scale_positive_weights(
    edges: &[(usize, usize)],
    weights: Option<&[f64]>,
) -> (Option<f64>, Option<Vec<f64>>) {
    let Some(ws) = weights else {
        return (None, None);
    };
    let max_w = edges
        .iter()
        .zip(ws.iter())
        .filter_map(|(&(u, v), &w)| (u != v).then_some(w))
        .fold(0.0_f64, f64::max);
    if max_w > 0.0 {
        (Some(max_w), Some(ws.iter().map(|&w| w / max_w).collect()))
    } else {
        (None, None)
    }
}

fn validate_er_inputs(
    n_nodes: usize,
    edges: &[(usize, usize)],
    weights: Option<&[f64]>,
    config: &ApproxErConfig,
) -> Result<(), SparsifyError> {
    if config.epsilon <= 0.0 || !config.epsilon.is_finite() {
        return Err(SparsifyError::InvalidEpsilon(config.epsilon));
    }
    if !config.cg_tol.is_finite() || config.cg_tol <= 0.0 {
        return Err(SparsifyError::InvalidCgTolerance(config.cg_tol));
    }
    if config.max_cg_iters == 0 {
        return Err(SparsifyError::InvalidMaxCgIters(0));
    }
    if config.max_dim == Some(0) {
        return Err(SparsifyError::InvalidMaxDim(0));
    }
    crate::check_edge_bounds(n_nodes, edges)?;
    if let Some(w) = weights {
        if w.len() != edges.len() {
            return Err(SparsifyError::WeightsLengthMismatch {
                weights: w.len(),
                edges: edges.len(),
            });
        }
        if let Some(&bad) = w.iter().find(|val| !val.is_finite() || **val <= 0.0) {
            return Err(SparsifyError::InvalidWeight(bad));
        }
    }
    Ok(())
}

struct WeightedLaplacian {
    neighbours: Vec<Vec<(usize, f64)>>,
    degree: Vec<f64>,
    inv_diag: Vec<f64>,
    comp_members: Vec<usize>,
    comp_offsets: Vec<usize>,
    resistance_floor: f64,
}

impl WeightedLaplacian {
    /// Orthogonally project `v` onto `range(L_w)` by subtracting each non-trivial
    /// connected component's mean.
    fn project_range(&self, v: &mut [f64]) {
        for win in self.comp_offsets.windows(2) {
            let members = &self.comp_members[win[0]..win[1]];
            let sum: f64 = members.iter().map(|&u| v[u]).sum();
            let mean = sum / count_to_f64(members.len());
            for &u in members {
                v[u] -= mean;
            }
        }
    }
}

/// Build weighted adjacency, weighted degree vector, Jacobi inverse diagonal,
/// CSR connected components for nullspace projection, and scale-equivariant
/// resistance floor (ignoring self-loops).
fn build_weighted_laplacian(
    n_nodes: usize,
    edges: &[(usize, usize)],
    weights: Option<&[f64]>,
) -> WeightedLaplacian {
    let mut neighbours: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_nodes];
    let mut degree: Vec<f64> = vec![0.0; n_nodes];
    for (idx, &(u, v)) in edges.iter().enumerate() {
        if u != v {
            let w = weights.map_or(1.0, |ws| ws[idx]);
            neighbours[u].push((v, w));
            neighbours[v].push((u, w));
            degree[u] += w;
            degree[v] += w;
        }
    }
    let inv_diag = degree
        .iter()
        .map(|&d| if d > 0.0 { 1.0 / d } else { 0.0 })
        .collect();
    let max_degree = degree.iter().copied().fold(0.0_f64, f64::max);
    let resistance_floor = if max_degree > 0.0 {
        (RESISTANCE_FLOOR_FACTOR / max_degree).max(f64::MIN_POSITIVE)
    } else {
        f64::MIN_POSITIVE
    };

    // Collect connected components of size >= 2 in CSR form for O(n) range projection.
    let mut visited = vec![false; n_nodes];
    let mut comp_members = Vec::with_capacity(n_nodes);
    let mut comp_offsets = vec![0usize];
    let mut stack = Vec::new();
    for start in 0..n_nodes {
        if visited[start] || neighbours[start].is_empty() {
            continue;
        }
        visited[start] = true;
        stack.push(start);
        while let Some(u) = stack.pop() {
            comp_members.push(u);
            for &(v, _) in &neighbours[u] {
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        comp_offsets.push(comp_members.len());
    }

    WeightedLaplacian {
        neighbours,
        degree,
        inv_diag,
        comp_members,
        comp_offsets,
        resistance_floor,
    }
}

/// Budget-checked allocation for the active streaming projection batch.
fn allocate_streaming_batch(n_nodes: usize, k: usize) -> Result<(usize, Vec<f64>), SparsifyError> {
    let too_large = || SparsifyError::ProjectionTooLarge { n_nodes, k };
    if k > MAX_PROJECTION_COLS || n_nodes.checked_mul(k).is_none() {
        return Err(too_large());
    }
    let batch_cap = k.min(STREAM_BATCH_COLS);
    let batch_entries =
        plekton_kernels::budget::check_product_budget(n_nodes, batch_cap, MAX_PROJECTION_ENTRIES)
            .ok_or_else(too_large)?;
    let mut batch: Vec<f64> = Vec::new();
    batch
        .try_reserve_exact(batch_entries)
        .map_err(|_| too_large())?;
    batch.resize(batch_entries, 0.0);
    Ok((batch_cap, batch))
}

/// Fill `cols` Gaussian-projected incidence columns from stream 0.
fn fill_projection_batch(
    active: &mut [f64],
    n_nodes: usize,
    cols: usize,
    edges: &[(usize, usize)],
    sqrt_weights: Option<&[f64]>,
    scale: f64,
    rng: &mut ChaCha8Rng,
) {
    active.fill(0.0);
    for col in 0..cols {
        let base = col * n_nodes;
        for (idx, &(u, v)) in edges.iter().enumerate() {
            if u == v {
                continue;
            }
            let gaussian: f64 = StandardNormal.sample(rng);
            let w_sqrt = sqrt_weights.map_or(1.0, |sw| sw[idx]);
            let value = gaussian * scale * w_sqrt;
            active[base + u] += value;
            active[base + v] -= value;
        }
    }
}

/// Accumulate `tr(L_w^+) ≈ Σ_j Σ_u (Z[u, j] - Z̄_j)²` over a solved batch.
#[allow(
    clippy::suboptimal_flops,
    reason = "plain mul+add keeps trace accumulation deterministic across targets"
)]
fn accumulate_centered_trace(active: &[f64], n_nodes: usize, cols: usize) -> f64 {
    let inv_n = 1.0 / count_to_f64(n_nodes);
    let mut acc = 0.0_f64;
    for col in 0..cols {
        let slice = &active[col * n_nodes..(col + 1) * n_nodes];
        let mean = slice.iter().sum::<f64>() * inv_n;
        let col_sq: f64 = slice.iter().map(|&z| (z - mean) * (z - mean)).sum();
        acc += col_sq;
    }
    acc
}

/// Accumulate `‖Z[u] − Z[v]‖²` across this batch's solved columns.
#[allow(
    clippy::suboptimal_flops,
    reason = "plain mul+add (no FMA) keeps approx_er golden bit-identical across targets"
)]
fn accumulate_edge_scores(
    scores: &mut [f64],
    edges: &[(usize, usize)],
    active: &[f64],
    n_nodes: usize,
    cols: usize,
) {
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
}

/// Per-thread scratch buffers for [`pcg_jacobi_into`].
struct CgScratch {
    x: Vec<f64>,
    residual: Vec<f64>,
    precond: Vec<f64>,
    direction: Vec<f64>,
    ap: Vec<f64>,
}

impl CgScratch {
    fn new(n: usize) -> Self {
        Self {
            x: vec![0.0; n],
            residual: vec![0.0; n],
            precond: vec![0.0; n],
            direction: vec![0.0; n],
            ap: vec![0.0; n],
        }
    }
}

/// Solve `L_w x = b` (`b ∈ range(L_w)`) for the pseudoinverse solution
/// `x = L_w^+ b` by nullspace-projected Jacobi-preconditioned conjugate
/// gradient, writing `x` back into `b`.
///
/// Returns `(iterations_used, converged)` where convergence is checked against
/// the relative L2 residual `‖r‖₂ ≤ tol · ‖b‖₂`.
#[allow(
    clippy::suboptimal_flops,
    reason = "plain mul+add (no FMA) keeps PCG rounding identical across platforms"
)]
fn pcg_jacobi_into(
    lap: &WeightedLaplacian,
    b: &mut [f64],
    max_iters: usize,
    tol: f64,
    scratch: &mut CgScratch,
) -> (usize, bool) {
    let n = b.len();
    let matvec = |x: &[f64], out: &mut [f64]| {
        for i in 0..n {
            let neighbour_sum: f64 = lap.neighbours[i].iter().map(|&(j, w)| w * x[j]).sum();
            out[i] = lap.degree[i] * x[i] - neighbour_sum;
        }
    };
    let dot = |a: &[f64], c: &[f64]| -> f64 { a.iter().zip(c).map(|(x, y)| x * y).sum() };

    scratch.x.fill(0.0);
    scratch.residual.copy_from_slice(b);
    lap.project_range(&mut scratch.residual);
    let b_norm = dot(&scratch.residual, &scratch.residual).sqrt();
    if !b_norm.is_finite() {
        b.copy_from_slice(&scratch.x);
        return (0, false);
    }
    if b_norm == 0.0 {
        b.copy_from_slice(&scratch.x);
        return (0, true);
    }
    let target = tol * b_norm;
    if b_norm <= target {
        b.copy_from_slice(&scratch.x);
        return (0, true);
    }

    for i in 0..n {
        scratch.precond[i] = lap.inv_diag[i] * scratch.residual[i];
    }
    lap.project_range(&mut scratch.precond);
    scratch.direction.copy_from_slice(&scratch.precond);
    let mut rz_old = dot(&scratch.residual, &scratch.precond);

    let mut iters = 0usize;
    let mut converged = false;
    for step in 1..=max_iters {
        iters = step;
        matvec(&scratch.direction, &mut scratch.ap);
        let denom = dot(&scratch.direction, &scratch.ap);
        if denom <= 0.0 || !denom.is_finite() {
            converged = dot(&scratch.residual, &scratch.residual).sqrt() <= target;
            break;
        }
        let alpha = rz_old / denom;
        let mut res_sq = 0.0_f64;
        for i in 0..n {
            scratch.x[i] += alpha * scratch.direction[i];
            scratch.residual[i] -= alpha * scratch.ap[i];
            res_sq += scratch.residual[i] * scratch.residual[i];
        }
        if res_sq.sqrt() <= target {
            converged = true;
            break;
        }
        lap.project_range(&mut scratch.residual);
        for i in 0..n {
            scratch.precond[i] = lap.inv_diag[i] * scratch.residual[i];
        }
        lap.project_range(&mut scratch.precond);
        let rz_new = dot(&scratch.residual, &scratch.precond);
        if rz_old <= 0.0 || !rz_old.is_finite() {
            break;
        }
        let beta = rz_new / rz_old;
        for i in 0..n {
            scratch.direction[i] = scratch.precond[i] + beta * scratch.direction[i];
        }
        rz_old = rz_new;
    }

    lap.project_range(&mut scratch.x);
    b.copy_from_slice(&scratch.x);
    (iters, converged)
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
        // Re-frozen deliberately in v0.2.0 when `approx_er_scores_weighted`
        // switched from ridge-regularised unpreconditioned CG (`L + 1e-6·I`)
        // to exact nullspace-projected Jacobi-preconditioned CG (`P D_w⁻¹ P`
        // on `range(L_w)`, zero ridge bias) with relative tolerance
        // `‖r‖₂ ≤ cg_tol · ‖b‖₂`. The projection still reads stream 0
        // exclusively, keeping stream 1 free for Strategy::Sampled and
        // sparsify_spectral.
        let edges = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)];
        let cases: [(u64, usize, [u64; 7]); 2] = [
            (
                1,
                8,
                [
                    0x3ff1_7014_1e50_01f0,
                    0x3fec_b535_62e2_a488,
                    0x3ff1_708e_5ee3_cab7,
                    0x4000_dcd2_8a61_68a4,
                    0x3fd5_9167_9149_420c,
                    0x3fed_f6f7_871e_a360,
                    0x3fe2_ab93_d019_294e,
                ],
            ),
            (
                7,
                4,
                [
                    0x3fdc_5b91_ced7_c907,
                    0x3fdb_4e92_86cf_c805,
                    0x3fd8_a085_294b_4d63,
                    0x3fe7_0e30_a16f_3272,
                    0x3fca_a196_7d73_c07e,
                    0x3fd0_f0c1_6aab_2914,
                    0x3fdb_058f_275f_b17c,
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
            assert_eq!(got, want, "seed {seed}, max_dim {max_dim}: {got:#018x?}");
        }
    }

    #[test]
    fn weighted_er_matches_inverse_weight_on_path() {
        // On a tree/path, exact R_eff(e) = 1 / w_e for every edge e.
        let edges = [(0, 1), (1, 2), (2, 3)];
        let weights = [0.5, 2.0, 4.0];
        let config = ApproxErConfig {
            epsilon: 0.08,
            seed: 123,
            max_dim: Some(512),
            ..ApproxErConfig::default()
        };
        let out = approx_er_scores_weighted(4, &edges, Some(&weights), &config).unwrap();
        assert!(out.diagnostics.converged);
        assert_eq!(out.diagnostics.unconverged_cols, 0);
        for (i, &w) in weights.iter().enumerate() {
            let exact = 1.0 / w;
            let rel = (out.scores[i] - exact).abs() / exact;
            assert!(
                rel < 0.15,
                "edge {i}: got {}, expected {exact} (rel err {rel})",
                out.scores[i]
            );
        }
    }

    #[test]
    fn total_effective_resistance_matches_kn_pn_and_none_when_disconnected() {
        // Complete graph K_10: exact R_tot = n - 1 = 9.0.
        let n = 10;
        let mut kn = Vec::new();
        for u in 0..n {
            for v in (u + 1)..n {
                kn.push((u, v));
            }
        }
        let cfg = ApproxErConfig {
            epsilon: 0.1,
            seed: 7,
            max_dim: Some(256),
            ..ApproxErConfig::default()
        };
        let complete_out = approx_er_scores_weighted(n, &kn, None, &cfg).unwrap();
        let complete_r = complete_out.total_effective_resistance.unwrap();
        assert!(
            ((complete_r - 9.0) / 9.0).abs() < 0.15,
            "K_10 R_tot got {complete_r}, expected ~9.0"
        );

        // Path P_8: exact R_tot = n*(n^2 - 1)/6 = 8*63/6 = 84.0.
        let path: Vec<(usize, usize)> = (0..7).map(|i| (i, i + 1)).collect();
        let path_out = approx_er_scores_weighted(8, &path, None, &cfg).unwrap();
        let path_r = path_out.total_effective_resistance.unwrap();
        assert!(
            ((path_r - 84.0) / 84.0).abs() < 0.15,
            "P_8 R_tot got {path_r}, expected ~84.0"
        );

        // Disconnected graph: R_tot is undefined (None), never fabricated.
        let disc = [(0, 1), (2, 3)];
        let out_disc = approx_er_scores_weighted(4, &disc, None, &cfg).unwrap();
        assert!(out_disc.total_effective_resistance.is_none());
    }

    #[test]
    fn diagnostics_flag_unconverged_when_budget_is_tiny() {
        let path: Vec<(usize, usize)> = (0..49).map(|i| (i, i + 1)).collect();
        let cfg = ApproxErConfig {
            epsilon: 0.3,
            seed: 5,
            max_cg_iters: 2,
            cg_tol: 1e-12,
            max_dim: Some(8),
        };
        let out = approx_er_scores_weighted(50, &path, None, &cfg).unwrap();
        assert!(!out.diagnostics.converged);
        assert!(out.diagnostics.unconverged_cols > 0);
        assert_eq!(out.diagnostics.max_iters_reached, 2);
        assert_eq!(out.diagnostics.projection_dim, 8);
    }

    #[test]
    fn high_dynamic_range_disconnected_extreme_scale_and_zero_params() {
        // 8-decade weight span across two disconnected triangles must not leak
        // ridge bias across components (exact ER on comp 2 = 2/(3 * 1e-4) = 6666.67).
        let disc = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)];
        let weights = [1e4, 1e4, 1e4, 1e-4, 1e-4, 1e-4];
        let cfg = ApproxErConfig {
            epsilon: 0.1,
            seed: 42,
            max_dim: Some(512),
            ..ApproxErConfig::default()
        };
        let out = approx_er_scores_weighted(6, &disc, Some(&weights), &cfg).unwrap();
        assert!(out.diagnostics.converged);
        let exact_comp2 = 2.0 / (3.0 * 1e-4);
        for &s in &out.scores[3..] {
            assert!(
                ((s - exact_comp2) / exact_comp2).abs() < 0.15,
                "comp 2 ER got {s}, expected ~{exact_comp2}"
            );
        }

        // Uniform 1e12 weights: exact scale equivariance (not clamped to 1e-10).
        let tri = [(0, 1), (1, 2), (0, 2)];
        let big_w = [1e12, 1e12, 1e12];
        let out_unit = approx_er_scores_weighted(3, &tri, None, &cfg).unwrap();
        let out_big = approx_er_scores_weighted(3, &tri, Some(&big_w), &cfg).unwrap();
        for (&s_unit, &s_big) in out_unit.scores.iter().zip(out_big.scores.iter()) {
            let scaled = s_big * 1e12;
            assert!(
                ((scaled - s_unit) / s_unit).abs() < 1e-10,
                "scale equivariance broken: unit={s_unit}, big*1e12={scaled}"
            );
        }

        // Zero solver/cap parameters are refused.
        assert!(matches!(
            approx_er_scores_weighted(
                3,
                &tri,
                None,
                &ApproxErConfig {
                    cg_tol: 0.0,
                    ..ApproxErConfig::default()
                }
            ),
            Err(SparsifyError::InvalidCgTolerance(_))
        ));
        assert!(matches!(
            approx_er_scores_weighted(
                3,
                &tri,
                None,
                &ApproxErConfig {
                    max_cg_iters: 0,
                    ..ApproxErConfig::default()
                }
            ),
            Err(SparsifyError::InvalidMaxCgIters(0))
        ));
        assert!(matches!(
            approx_er_scores_weighted(
                3,
                &tri,
                None,
                &ApproxErConfig {
                    max_dim: Some(0),
                    ..ApproxErConfig::default()
                }
            ),
            Err(SparsifyError::InvalidMaxDim(0))
        ));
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

    #[test]
    fn extreme_finite_weights_converge_without_overflow_or_zero_scores() {
        // 3-node path with 1e308 weights: degree[1] = 2e308 would overflow without max_w scaling.
        let edges = [(0, 1), (1, 2)];
        let huge = [1e308, 1e308];
        let cfg = ApproxErConfig {
            epsilon: 0.1,
            seed: 7,
            max_dim: Some(128),
            ..ApproxErConfig::default()
        };
        let out_huge = approx_er_scores_weighted(3, &edges, Some(&huge), &cfg).unwrap();
        assert!(out_huge.diagnostics.converged);
        for &s in &out_huge.scores {
            assert!(s.is_finite() && s > 0.0, "got {s}");
            // Expected R_eff on a path edge of weight 1e308 is ~1e-308.
            assert!(
                s.mul_add(1e308, -1.0).abs() < 0.35,
                "scaled score={}",
                s * 1e308
            );
        }
        let tot_huge = out_huge.total_effective_resistance.unwrap();
        assert!(tot_huge.is_finite() && tot_huge > 0.0);

        // Star with 1e307 weights (previously triggered +inf <= +inf false convergence).
        let star = [(0, 1), (0, 2), (0, 3), (0, 4)];
        let w_star = [1e307; 4];
        let out_star = approx_er_scores_weighted(5, &star, Some(&w_star), &cfg).unwrap();
        assert!(out_star.diagnostics.converged);
        assert!(out_star
            .scores
            .iter()
            .all(|&s| s.is_finite() && s.mul_add(1e307, -1.0).abs() < 0.35));
    }
}
