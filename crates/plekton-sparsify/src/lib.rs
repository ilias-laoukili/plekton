// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! # plekton-sparsify
//!
//! Principled edge-sparsification strategies for undirected graphs.
//!
//! Given an undirected graph and a per-edge importance score, this crate selects
//! a subset of edges under a target retention ratio. Scores come from
//! [`plekton_metrics::similarity`] (Jaccard, Adamic-Adar, feature cosine, degree
//! product); the selection strategy decides *which* scored edges to keep while
//! preserving the structural properties a GNN relies on.
//!
//! ## Strategies
//!
//! | [`Strategy`] | Selection rule |
//! |---|---|
//! | [`Strategy::Threshold`]   | hard top-k (or bottom-k) by score |
//! | [`Strategy::DegreeAware`] | top-k with a per-node minimum-degree guarantee |
//! | [`Strategy::Sampled`]     | weighted sampling without replacement (`ChaCha8Rng`) |
//!
//! Four further modules compute their own structural or statistical criteria
//! rather than taking a [`Strategy`] over supplied similarity scores:
//!
//! - [`approx_er`] — unweighted and weighted approximate effective resistance
//!   (Spielman–Srivastava Johnson–Lindenstrauss projection + nullspace-projected
//!   Jacobi-PCG solver, also returning `total_effective_resistance`), combined
//!   with unweighted sampling without replacement via
//!   [`sparsify_resistance_sampled`] (kept edges are not reweighted, so that
//!   helper carries no spectral guarantee).
//! - [`spectral`] — true unbiased reweighted Spielman–Srivastava spectral
//!   sparsification via [`sparsify_spectral`] (`SpectralMode::Independent` and
//!   `SpectralMode::WithReplacement`).
//! - [`disparity`] — the Serrano–Boguñá–Vespignani disparity filter via
//!   [`disparity_filter`], with optional Bonferroni or Benjamini–Hochberg
//!   corrections ([`MultipleTestingCorrection`]).
//! - [`backbone`] — the shortest-path-preserving metric backbone, via
//!   [`sparsify_metric_backbone`].
//!
//! Score-based selection accepts a [`Guard`]: [`Guard::Off`], [`Guard::Isolates`]
//! (ensures no previously connected node becomes isolated), or [`Guard::Forest`]
//! (preserves component connectivity via a maximum-weight spanning forest).
//!
//! ## Quick start
//!
//! ```
//! use plekton_sparsify::{sparsify_with_metric, Guard, Metric, Strategy};
//!
//! // A triangle plus one weak bridge edge (3)-(0).
//! let edges = [(0, 1), (0, 2), (1, 2), (0, 3)];
//! let strategy = Strategy::Threshold {
//!     retention_ratio: 0.75,
//!     keep_lowest: false,
//! };
//!
//! let result = sparsify_with_metric(
//!     4,
//!     &edges,
//!     None,
//!     Metric::Jaccard,
//!     strategy,
//!     /* ignore_self_loops = */ true,
//!     Guard::Isolates,
//! )
//! .expect("valid inputs");
//!
//! // Node 3 keeps its only edge: the guard gives it back.
//! assert!(result.kept_edges.contains(&(0, 3)));
//! ```

// Public API surface: every exported strategy, metric, and error variant is
// documented so integrators understand the selection semantics.
#![warn(missing_docs)]

pub mod approx_er;
pub mod backbone;
pub mod disparity;
pub mod spectral;
pub mod strategy;

mod ops;

pub use approx_er::{
    approx_er_scores, approx_er_scores_weighted, ApproxErConfig, ApproxErDiagnostics,
    ApproxErOutput, MAX_PROJECTION_COLS, MAX_PROJECTION_ENTRIES,
};
pub use backbone::{
    metric_backbone, proximity_backbone, proximity_to_distance, proximity_to_distance_with,
    ProximityTransform,
};
pub use disparity::{disparity_filter, DisparityResult, MultipleTestingCorrection};
pub use spectral::{sparsify_spectral, SpectralMode, SpectralSparsifyResult, MAX_SPECTRAL_SAMPLES};
pub use strategy::{Guard, Metric, Strategy};

use std::cmp::Ordering;

use plekton_metrics::count_to_f64;

/// The outcome of a sparsification call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparsifyResult {
    /// The retained edges, a subset of the input in the same order.
    pub kept_edges: Vec<(usize, usize)>,
    /// Boolean keep-mask aligned with the input `edges` slice.
    pub kept_mask: Vec<bool>,
}

/// Errors returned by [`sparsify`] and [`sparsify_with_metric`].
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum SparsifyError {
    /// `retention_ratio` was outside the half-open interval `(0, 1]`.
    #[error("retention_ratio must be in (0, 1], got {0}")]
    InvalidRatio(f64),
    /// The `scores` slice length did not match the number of edges.
    #[error("scores length ({scores}) does not match edge count ({edges})")]
    LengthMismatch {
        /// Number of scores supplied.
        scores: usize,
        /// Number of edges supplied.
        edges: usize,
    },
    /// [`Metric::FeatureCosine`] was requested without node features.
    #[error("feature_cosine requires node features")]
    MissingFeatures,
    /// A feature dimension of zero was supplied.
    #[error("feat_dim must be non-zero")]
    ZeroFeatureDim,
    /// The approximate-effective-resistance `epsilon` was not a finite number
    /// `> 0`.
    #[error("epsilon must be a finite number > 0, got {0}")]
    InvalidEpsilon(f64),
    /// The metric-backbone tolerance `epsilon` was not a finite number `>= 0`.
    #[error("epsilon must be a finite number >= 0, got {0}")]
    InvalidTolerance(f64),
    /// An edge distance supplied to [`metric_backbone`] was negative or non-finite.
    #[error("edge distance must be finite and >= 0, got {0}")]
    InvalidDistance(f64),
    /// The `n_nodes × k` Johnson-Lindenstrauss projection cannot be allocated.
    /// `k` grows as `1/ε²`, so a vanishing `epsilon` overflows it.
    #[error("the {n_nodes} x {k} JL projection cannot be allocated; raise epsilon or set max_dim")]
    ProjectionTooLarge {
        /// Number of nodes (rows of the projection).
        n_nodes: usize,
        /// JL dimension (columns of the projection).
        k: usize,
    },
    /// An edge endpoint lay outside `0..n_nodes`.
    #[error("edge references node {node}, outside 0..{n_nodes}")]
    EdgeOutOfRange {
        /// The out-of-range node id.
        node: usize,
        /// Declared node count.
        n_nodes: usize,
    },
    /// Node feature slice length did not equal `n_nodes * feat_dim`.
    #[error("features length ({actual}) does not match n_nodes * feat_dim ({expected})")]
    FeatureLengthMismatch {
        /// Actual slice length supplied.
        actual: usize,
        /// Expected length `n_nodes * feat_dim`.
        expected: usize,
    },
    /// An edge weight was non-finite or `<= 0`, or too large to be divided by its
    /// keep probability in [`sparsify_spectral`].
    #[error("edge weight must be > 0, finite, and small enough to be reweighted, got {0:?}")]
    InvalidWeight(f64),
    /// The `weights` slice length did not match the number of edges.
    #[error("weights length ({weights}) does not match edge count ({edges})")]
    WeightsLengthMismatch {
        /// Number of weights supplied.
        weights: usize,
        /// Number of edges supplied.
        edges: usize,
    },
    /// Disparity filter significance level `alpha` was outside `(0, 1]`.
    #[error("alpha must be finite and in (0, 1], got {0}")]
    InvalidAlpha(f64),
    /// Spectral with-replacement sample count was zero.
    #[error("n_samples must be >= 1, got {0}")]
    InvalidSampleCount(usize),
    /// Spectral with-replacement sample count exceeded
    /// [`MAX_SPECTRAL_SAMPLES`] and the edge count.
    #[error("n_samples must be <= {max} (the larger of 10^8 and the edge count), got {n_samples}")]
    TooManySamples {
        /// Requested number of draws.
        n_samples: usize,
        /// The cap that applied.
        max: usize,
    },
    /// Conjugate-gradient convergence tolerance was not finite and `> 0`.
    #[error("cg_tol must be a finite number > 0, got {0}")]
    InvalidCgTolerance(f64),
    /// Maximum CG iteration count was zero.
    #[error("max_cg_iters must be >= 1, got {0}")]
    InvalidMaxCgIters(usize),
    /// JL projection dimension cap `max_dim` was zero.
    #[error("max_dim must be >= 1, got {0}")]
    InvalidMaxDim(usize),
}

/// Verify every edge endpoint is strictly below `n_nodes`.
pub(crate) fn check_edge_bounds(
    n_nodes: usize,
    edges: &[(usize, usize)],
) -> Result<(), SparsifyError> {
    for &(u, v) in edges {
        if u >= n_nodes {
            return Err(SparsifyError::EdgeOutOfRange { node: u, n_nodes });
        }
        if v >= n_nodes {
            return Err(SparsifyError::EdgeOutOfRange { node: v, n_nodes });
        }
    }
    Ok(())
}

/// Number of edges to keep for a retention ratio: `⌊n_edges · ratio⌋`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "ratio ∈ (0,1] so the floored product is ≤ n_edges and non-negative"
)]
fn num_to_keep(n_edges: usize, retention_ratio: f64) -> usize {
    // `100 * 0.29` is `28.999999999999996` in `f64`: undo that rounding before the floor.
    (count_to_f64(n_edges) * retention_ratio * (1.0 + f64::EPSILON)).floor() as usize
}

/// Compute per-edge scores with a [`plekton_metrics::similarity`] metric.
///
/// `features` is `Some((flat_row_major, feat_dim))` for [`Metric::FeatureCosine`]
/// and may be `None` for the structural metrics. `ignore_self_loops` is normally
/// `true`, so a self-loop never makes a node its own neighbour (see
/// [`plekton_metrics::similarity`]).
///
/// # Errors
/// Returns [`SparsifyError::EdgeOutOfRange`], [`SparsifyError::MissingFeatures`],
/// [`SparsifyError::ZeroFeatureDim`], or [`SparsifyError::FeatureLengthMismatch`]
/// on invalid inputs.
pub fn score_edges(
    metric: Metric,
    n_nodes: usize,
    edges: &[(usize, usize)],
    features: Option<(&[f32], usize)>,
    ignore_self_loops: bool,
) -> Result<Vec<f64>, SparsifyError> {
    use plekton_metrics::similarity;
    check_edge_bounds(n_nodes, edges)?;
    let scores = match metric {
        Metric::Jaccard => similarity::jaccard_scores(n_nodes, edges, ignore_self_loops),
        Metric::AdamicAdar => similarity::adamic_adar_scores(n_nodes, edges, ignore_self_loops),
        Metric::DegreeProduct => {
            similarity::degree_product_scores(n_nodes, edges, ignore_self_loops)
        }
        Metric::FeatureCosine => {
            let (feature_rows, feat_dim) = features.ok_or(SparsifyError::MissingFeatures)?;
            if feat_dim == 0 {
                return Err(SparsifyError::ZeroFeatureDim);
            }
            let expected = n_nodes.saturating_mul(feat_dim);
            if feature_rows.len() != expected {
                return Err(SparsifyError::FeatureLengthMismatch {
                    actual: feature_rows.len(),
                    expected,
                });
            }
            similarity::feature_cosine_scores(edges, feature_rows, feat_dim).map_err(|err| {
                match err {
                    similarity::SimilarityError::ZeroFeatureDim => SparsifyError::ZeroFeatureDim,
                    similarity::SimilarityError::FeatureLengthMismatch { actual, .. } => {
                        SparsifyError::FeatureLengthMismatch { actual, expected }
                    }
                }
            })?
        }
    };
    Ok(scores)
}

/// Select a subset of edges under the given [`Strategy`] and pre-computed
/// scores, then apply `guard`.
///
/// `scores` must be aligned with `edges` (one score per edge). With
/// [`Guard::Isolates`], every node that had at least one edge in the input keeps
/// at least one edge in the output (its highest-scoring incident edge is
/// restored if the selection dropped them all) — required for GNNs that divide
/// by node degree. The guard does not keep the graph connected; see [`Guard`].
///
/// # Errors
/// - [`SparsifyError::InvalidRatio`] if the strategy's `retention_ratio` is not
///   in `(0, 1]`.
/// - [`SparsifyError::LengthMismatch`] if `scores.len() != edges.len()`.
pub fn sparsify(
    n_nodes: usize,
    edges: &[(usize, usize)],
    scores: &[f64],
    strategy: &Strategy,
    guard: Guard,
) -> Result<SparsifyResult, SparsifyError> {
    let retention_ratio = strategy.retention_ratio();
    if !retention_ratio.is_finite() || retention_ratio <= 0.0 || retention_ratio > 1.0 {
        return Err(SparsifyError::InvalidRatio(retention_ratio));
    }
    if scores.len() != edges.len() {
        return Err(SparsifyError::LengthMismatch {
            scores: scores.len(),
            edges: edges.len(),
        });
    }
    check_edge_bounds(n_nodes, edges)?;

    let num_keep = num_to_keep(edges.len(), retention_ratio);

    let mut mask = match *strategy {
        Strategy::Threshold { keep_lowest, .. } => {
            ops::threshold::select(scores, num_keep, keep_lowest)
        }
        Strategy::DegreeAware { min_per_node, .. } => {
            ops::degree_aware::select(n_nodes, edges, scores, num_keep, min_per_node)
        }
        Strategy::Sampled { seed, .. } => ops::sampled::select(scores, num_keep, seed),
    };

    match guard {
        Guard::Off => {}
        Guard::Isolates => restore_isolates(n_nodes, edges, scores, &mut mask),
        Guard::Forest => restore_forest(n_nodes, edges, scores, &mut mask),
    }

    let kept_edges = edges
        .iter()
        .zip(&mask)
        .filter_map(|(&edge, &keep)| keep.then_some(edge))
        .collect();

    Ok(SparsifyResult {
        kept_edges,
        kept_mask: mask,
    })
}

/// Score edges with `metric` and then [`sparsify`] them in one call.
///
/// # Errors
/// Propagates errors from [`score_edges`] and [`sparsify`].
pub fn sparsify_with_metric(
    n_nodes: usize,
    edges: &[(usize, usize)],
    features: Option<(&[f32], usize)>,
    metric: Metric,
    strategy: Strategy,
    ignore_self_loops: bool,
    guard: Guard,
) -> Result<SparsifyResult, SparsifyError> {
    let ratio = strategy.retention_ratio();
    if !ratio.is_finite() || ratio <= 0.0 || ratio > 1.0 {
        return Err(SparsifyError::InvalidRatio(ratio));
    }
    let scores = score_edges(metric, n_nodes, edges, features, ignore_self_loops)?;
    sparsify(n_nodes, edges, &scores, &strategy, guard)
}

/// Keep a `retention_ratio` share of the edges, sampled by approximate
/// effective resistance.
///
/// [`approx_er_scores`] scores the edges, then [`Strategy::Sampled`] keeps
/// `⌊retention_ratio · E⌋` of them by weighted sampling without replacement, so
/// high-resistance (bridge-like) edges are likely to stay.
///
/// This is **not** spectral sparsification. Spielman and Srivastava draw `q`
/// edges independently with replacement, edge `e` with probability `p_e`
/// proportional to `w_e · R_e`, and give each draw the weight `w_e / (q · p_e)`;
/// that reweighting is what preserves the Laplacian quadratic form. Here the
/// kept edges keep their unit weight, so no spectral bound applies.
///
/// `config.seed` drives both steps without sharing draws: the projection reads
/// stream 0 of `ChaCha8Rng::seed_from_u64(seed)` and the sampling stream 1.
///
/// # Errors
/// Propagates errors from [`approx_er_scores`] (e.g. an invalid `epsilon`) and
/// from [`sparsify`] (e.g. an out-of-range `retention_ratio`).
pub fn sparsify_resistance_sampled(
    n_nodes: usize,
    edges: &[(usize, usize)],
    retention_ratio: f64,
    config: &ApproxErConfig,
    guard: Guard,
) -> Result<SparsifyResult, SparsifyError> {
    if !retention_ratio.is_finite() || retention_ratio <= 0.0 || retention_ratio > 1.0 {
        return Err(SparsifyError::InvalidRatio(retention_ratio));
    }
    let scores = approx_er_scores(n_nodes, edges, config)?;
    let strategy = Strategy::Sampled {
        retention_ratio,
        seed: config.seed,
    };
    sparsify(n_nodes, edges, &scores, &strategy, guard)
}

/// Metric-backbone sparsification driven by a [`plekton_metrics::similarity`]
/// metric: score edges, invert the (similarity) scores to distances, then keep
/// only shortest-path-preserving edges.
///
/// The retained fraction is determined by graph structure, not a ratio (see
/// [`backbone::proximity_backbone`]). All [`Metric`] variants are similarities, so
/// the [`proximity_to_distance`] inversion uses the similarity form.
///
/// # Errors
/// Propagates errors from [`score_edges`] and [`backbone::metric_backbone`].
pub fn sparsify_metric_backbone(
    n_nodes: usize,
    edges: &[(usize, usize)],
    features: Option<(&[f32], usize)>,
    metric: Metric,
    epsilon: f64,
    ignore_self_loops: bool,
) -> Result<SparsifyResult, SparsifyError> {
    if !epsilon.is_finite() || epsilon < 0.0 {
        return Err(SparsifyError::InvalidTolerance(epsilon));
    }
    let scores = score_edges(metric, n_nodes, edges, features, ignore_self_loops)?;
    let distances = proximity_to_distance(&scores, false);
    backbone::backbone_above(1.0, n_nodes, edges, &distances, epsilon)
}

/// [`Guard::Isolates`]: restore one incident edge for every node that the
/// selection would isolate, backed by the Verus-verified
/// [`plekton_kernels::isolates::apply_isolates_guard`].
///
/// A node that had `≥ 1` edge in the input but `0` in the current mask has its
/// highest-scoring incident edge re-added. Adding an edge covers both of its
/// endpoints, so nodes are processed once and the running kept status is
/// updated as edges are restored.
fn restore_isolates(
    n_nodes: usize,
    edges: &[(usize, usize)],
    scores: &[f64],
    mask: &mut Vec<bool>,
) {
    // `(is_non_loop, score, edge_index)` — real edges always rank ahead of self-loops
    // so a tie (e.g. Jaccard 0.0) never restores `(u, u)` instead of a real bridge.
    let mut best_scored: Vec<Option<(bool, f64, usize)>> = vec![None; n_nodes];

    let mut note = |node: usize, edge_index: usize, non_loop: bool| {
        let score = scores[edge_index];
        let better = best_scored[node].is_none_or(|current| {
            (non_loop && !current.0)
                || (non_loop == current.0
                    && ops::cmp_score_desc(score, current.1) == Ordering::Less)
        });
        if better {
            best_scored[node] = Some((non_loop, score, edge_index));
        }
    };

    for (edge_index, &(u, v)) in edges.iter().enumerate() {
        let non_loop = u != v;
        note(u, edge_index, non_loop);
        if non_loop {
            note(v, edge_index, true);
        }
    }

    let best_incident: Vec<Option<usize>> = best_scored
        .into_iter()
        .map(|entry| entry.map(|(_, _, idx)| idx))
        .collect();
    plekton_kernels::isolates::apply_isolates_guard(n_nodes, edges, &best_incident, mask);
}

/// [`Guard::Forest`]: restore a maximum-score spanning forest across any
/// connected components broken by the selection (Kruskal's algorithm with
/// deterministic tie-breaking by ascending edge index, backed by the
/// Verus-verified [`plekton_kernels::union_find::DisjointSet`]).
fn restore_forest(n_nodes: usize, edges: &[(usize, usize)], scores: &[f64], mask: &mut [bool]) {
    if n_nodes == 0 || edges.is_empty() {
        return;
    }
    let mut ds = plekton_kernels::union_find::DisjointSet::new(n_nodes);

    for (idx, &(u, v)) in edges.iter().enumerate() {
        if u != v && mask[idx] {
            ds.union(u, v);
        }
    }
    if ds.n_components() <= 1 {
        return;
    }

    let mut unselected: Vec<usize> = edges
        .iter()
        .enumerate()
        .filter_map(|(idx, &(u, v))| {
            (u != v && !mask[idx] && ds.find(u) != ds.find(v)).then_some(idx)
        })
        .collect();

    unselected.sort_by(|&a, &b| ops::cmp_score_desc(scores[a], scores[b]).then(a.cmp(&b)));
    for idx in unselected {
        let (u, v) = edges[idx];
        if ds.union(u, v) {
            mask[idx] = true;
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unwrap keeps test assertions terse")]
mod tests {
    use super::*;

    // Triangle (0,1,2) with a weak pendant bridge (0,3): node 3 has degree 1.
    const EDGES: [(usize, usize); 4] = [(0, 1), (0, 2), (1, 2), (0, 3)];

    fn jaccard(edges: &[(usize, usize)], n: usize) -> Vec<f64> {
        plekton_metrics::similarity::jaccard_scores(n, edges, true)
    }

    #[test]
    fn threshold_keeps_highest_scoring() {
        // Jaccard: triangle edges share a neighbour (>0); bridge (0,3) scores 0.
        let scores = jaccard(&EDGES, 4);
        let strategy = Strategy::Threshold {
            retention_ratio: 0.75,
            keep_lowest: false,
        };
        // Without the guard, the 3 triangle edges are kept.
        let result = sparsify(4, &EDGES, &scores, &strategy, Guard::Off).unwrap();
        assert_eq!(result.kept_edges, vec![(0, 1), (0, 2), (1, 2)]);
    }

    #[test]
    fn invalid_ratio_is_rejected() {
        let scores = jaccard(&EDGES, 4);
        for bad in [0.0, -0.1, 1.5] {
            let strategy = Strategy::Threshold {
                retention_ratio: bad,
                keep_lowest: false,
            };
            assert_eq!(
                sparsify(4, &EDGES, &scores, &strategy, Guard::Off),
                Err(SparsifyError::InvalidRatio(bad)),
            );
        }
    }

    #[test]
    fn length_mismatch_is_rejected() {
        let strategy = Strategy::Threshold {
            retention_ratio: 0.5,
            keep_lowest: false,
        };
        let err = sparsify(4, &EDGES, &[0.0, 0.0], &strategy, Guard::Off).unwrap_err();
        assert_eq!(
            err,
            SparsifyError::LengthMismatch {
                scores: 2,
                edges: 4
            }
        );
    }

    #[test]
    fn isolates_guard_saves_the_pendant_node() {
        // Aggressive threshold would drop the low-Jaccard bridge (0,3), isolating
        // node 3. The isolates guard must restore it.
        let scores = jaccard(&EDGES, 4);
        let strategy = Strategy::Threshold {
            retention_ratio: 0.5, // keep 2 edges
            keep_lowest: false,
        };
        let without = sparsify(4, &EDGES, &scores, &strategy, Guard::Off).unwrap();
        assert!(!without.kept_edges.contains(&(0, 3)));

        let with = sparsify(4, &EDGES, &scores, &strategy, Guard::Isolates).unwrap();
        assert!(with.kept_edges.contains(&(0, 3)));
        // Every node ends with at least one incident edge.
        let mut degree = [0usize; 4];
        for &(u, v) in &with.kept_edges {
            degree[u] += 1;
            degree[v] += 1;
        }
        assert!(degree.iter().all(|&d| d >= 1));
    }

    #[test]
    fn isolates_guard_does_not_keep_a_path_connected() {
        // A 40-node path whose scores alternate high and low: the threshold keeps
        // 19 of the 20 high edges (0,1), (2,3), …, (38,39) — ties go to the later
        // edges, so (0,1) is the one left out — and the guard gives (0,1) back to
        // the two nodes it would have stranded. No node is isolated, yet the path
        // falls into 20 disjoint pairs: the guard is not a connectivity guarantee.
        let path: Vec<(usize, usize)> = (0..39).map(|i| (i, i + 1)).collect();
        let scores: Vec<f64> = (0..39)
            .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
            .collect();
        let strategy = Strategy::Threshold {
            retention_ratio: 0.5, // ⌊39 · 0.5⌋ = 19 edges
            keep_lowest: false,
        };
        let result = sparsify(40, &path, &scores, &strategy, Guard::Isolates).unwrap();

        let mut degree = [0usize; 40];
        for &(u, v) in &result.kept_edges {
            degree[u] += 1;
            degree[v] += 1;
        }
        assert!(degree.iter().all(|&d| d >= 1), "a node was left isolated");
        assert_eq!(
            plekton_metrics::components::count_components(40, &result.kept_edges),
            20
        );
        // The restored edge comes on top of the 19 the threshold aimed for.
        assert_eq!(result.kept_edges.len(), 20);

        // Without the guard, ascending tie-breaking drops the last tied edge (38, 39).
        let unguarded = sparsify(40, &path, &scores, &strategy, Guard::Off).unwrap();
        assert_eq!(unguarded.kept_edges.len(), 19);
        assert!(!unguarded.kept_edges.contains(&(38, 39)));
        assert!(unguarded.kept_edges.iter().all(|&(u, v)| u < 38 && v < 38));
    }

    #[test]
    fn degree_aware_guarantees_min_edge_per_node() {
        let scores = jaccard(&EDGES, 4);
        let strategy = Strategy::DegreeAware {
            retention_ratio: 0.25, // budget of 1, but every node must keep one
            min_per_node: 1,
        };
        let result = sparsify(4, &EDGES, &scores, &strategy, Guard::Off).unwrap();
        let mut degree = [0usize; 4];
        for &(u, v) in &result.kept_edges {
            degree[u] += 1;
            degree[v] += 1;
        }
        assert!(degree.iter().all(|&d| d >= 1));
    }

    #[test]
    fn sampled_is_deterministic_per_seed() {
        let scores = jaccard(&EDGES, 4);
        let strategy = Strategy::Sampled {
            retention_ratio: 0.5,
            seed: 7,
        };
        let a = sparsify(4, &EDGES, &scores, &strategy, Guard::Off).unwrap();
        let b = sparsify(4, &EDGES, &scores, &strategy, Guard::Off).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn ratio_one_keeps_all_edges() {
        let scores = jaccard(&EDGES, 4);
        let strategy = Strategy::Threshold {
            retention_ratio: 1.0,
            keep_lowest: false,
        };
        let result = sparsify(4, &EDGES, &scores, &strategy, Guard::Off).unwrap();
        assert_eq!(result.kept_edges, EDGES.to_vec());
    }

    #[test]
    fn the_kept_count_is_not_short_by_one() {
        // The floating-point products are just below 29 and 57.
        assert_eq!(num_to_keep(100, 0.29), 29);
        assert_eq!(num_to_keep(100, 0.57), 57);
        assert_eq!(num_to_keep(39, 0.5), 19);
        assert_eq!(num_to_keep(7, 1.0), 7);
    }

    #[test]
    fn a_raised_stop_flag_ends_the_long_selections() {
        use std::sync::{atomic::AtomicBool, Arc};

        let triangle = [(0, 1), (0, 2), (1, 2)];
        let config = ApproxErConfig::default();
        let draws = SpectralMode::WithReplacement {
            n_samples: Some(10),
        };
        plekton_metrics::stop::set(Arc::new(AtomicBool::new(true)));
        let resistance = approx_er_scores_weighted(3, &triangle, None, &config);
        let backbone = metric_backbone(3, &triangle, &[1.0; 3], 1e-9);
        let spectral = sparsify_spectral(3, &triangle, None, 0.5, draws, &config);
        plekton_metrics::stop::set(Arc::default());

        let diagnostics = resistance.unwrap().diagnostics;
        assert!(!diagnostics.converged);
        assert_eq!(diagnostics.unconverged_cols, diagnostics.projection_dim);
        assert_eq!(backbone.unwrap().kept_mask, [false; 3]);
        assert_eq!(spectral.unwrap().kept_mask, [false; 3]);
    }

    #[test]
    fn feature_cosine_missing_features_errors() {
        let err = score_edges(Metric::FeatureCosine, 4, &EDGES, None, true).unwrap_err();
        assert_eq!(err, SparsifyError::MissingFeatures);
    }

    #[test]
    fn nan_retention_ratio_errors_and_nan_score_does_not_beat_finite_in_guard() {
        let bad = Strategy::Threshold {
            retention_ratio: f64::NAN,
            keep_lowest: false,
        };
        assert!(matches!(
            sparsify(4, &EDGES, &[0.5; 4], &bad, Guard::Off),
            Err(SparsifyError::InvalidRatio(_))
        ));

        // Node 0 has two incident edges: edge 0 (score 0.8) and edge 1 (score NaN).
        // With budget 1 keeping edge 2, Guard::Isolates must restore edge 0, not NaN edge 1.
        let edges = [(0, 1), (0, 2), (1, 2)];
        let scores = [0.8, f64::NAN, 1.0];
        let strategy = Strategy::Threshold {
            retention_ratio: 0.34,
            keep_lowest: false,
        };
        let res = sparsify(3, &edges, &scores, &strategy, Guard::Isolates).unwrap();
        assert!(res.kept_mask[0], "finite edge 0 must beat NaN edge 1");
        assert!(
            !res.kept_mask[1],
            "NaN edge 1 must not override finite edge 0"
        );
    }

    #[test]
    fn isolates_guard_prefers_pos_inf_over_finite_and_rejects_bad_bounds() {
        let edges = [(0, 1), (0, 2), (1, 2)];
        let scores = [0.5, f64::INFINITY, 1.0];
        let strategy = Strategy::Threshold {
            retention_ratio: 0.34,
            keep_lowest: true,
        };
        let res = sparsify(3, &edges, &scores, &strategy, Guard::Isolates).unwrap();
        assert!(res.kept_mask[1], "+Inf edge 1 must beat finite edge 0");

        assert_eq!(
            sparsify(2, &[(0, 5)], &[1.0], &strategy, Guard::Off),
            Err(SparsifyError::EdgeOutOfRange {
                node: 5,
                n_nodes: 2
            })
        );
        assert_eq!(
            score_edges(
                Metric::FeatureCosine,
                4,
                &[(0, 3)],
                Some((&[1.0_f32, 0.0], 2)),
                true
            ),
            Err(SparsifyError::FeatureLengthMismatch {
                actual: 2,
                expected: 8
            })
        );
    }

    #[test]
    fn convenience_wrappers_and_degree_aware_phase2_work() {
        let config = ApproxErConfig {
            epsilon: 0.3,
            max_dim: Some(16),
            seed: 42,
            ..ApproxErConfig::default()
        };
        let rs = sparsify_resistance_sampled(4, &EDGES, 0.5, &config, Guard::Isolates).unwrap();
        assert!(rs.kept_edges.len() >= 2);
        assert!(matches!(
            sparsify_resistance_sampled(4, &EDGES, 0.0, &config, Guard::Off),
            Err(SparsifyError::InvalidRatio(_))
        ));

        let bb = sparsify_metric_backbone(4, &EDGES, None, Metric::Jaccard, 1e-9, true).unwrap();
        assert_ne!(bb.kept_edges, [] as [(usize, usize); 0]);
        assert!(matches!(
            sparsify_metric_backbone(4, &EDGES, None, Metric::Jaccard, -1.0, true),
            Err(SparsifyError::InvalidTolerance(_))
        ));

        // DegreeAware Phase 2: min_per_node=0 leaves all selection to global budget.
        let scores = [0.1, 0.9, 0.2, 0.8];
        let da = sparsify(
            4,
            &EDGES,
            &scores,
            &Strategy::DegreeAware {
                retention_ratio: 0.5,
                min_per_node: 0,
            },
            Guard::Off,
        )
        .unwrap();
        assert_eq!(da.kept_mask, vec![false, true, false, true]);
    }

    #[test]
    fn forest_guard_preserves_connected_components_and_prefers_high_scores() {
        // 40-node path: aggressive threshold breaks it into 20 components under
        // Guard::Isolates, but Guard::Forest must keep all 39 edges (1 component).
        let path: Vec<(usize, usize)> = (0..39).map(|i| (i, i + 1)).collect();
        let scores: Vec<f64> = (0..39)
            .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
            .collect();
        let strategy = Strategy::Threshold {
            retention_ratio: 0.25,
            keep_lowest: false,
        };
        let res = sparsify(40, &path, &scores, &strategy, Guard::Forest).unwrap();
        assert_eq!(
            plekton_metrics::components::count_components(40, &res.kept_edges),
            1
        );
        assert_eq!(res.kept_edges.len(), 39);

        // Two disconnected triangles (2 components): Guard::Forest keeps a spanning
        // forest of at least 4 edges preserving exactly 2 components and preferring
        // the highest-scoring edges in each triangle.
        let two_tris = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)];
        let tri_scores = [0.9, 0.8, 0.1, 0.2, 0.95, 0.85];
        let res2 = sparsify(
            6,
            &two_tris,
            &tri_scores,
            &Strategy::Threshold {
                retention_ratio: 0.2, // budget = 1 edge
                keep_lowest: false,
            },
            Guard::Forest,
        )
        .unwrap();
        assert_eq!(
            plekton_metrics::components::count_components(6, &res2.kept_edges),
            2
        );
        assert_eq!(res2.kept_edges.len(), 4);
        assert!(!res2.kept_mask[2], "lowest edge in triangle 1 dropped");
        assert!(!res2.kept_mask[3], "lowest edge in triangle 2 dropped");
    }

    #[test]
    fn isolates_guard_prefers_real_edge_over_self_loop_even_on_tie() {
        // Self-loop (0, 0) appears before real edge (0, 1) with equal or higher score.
        // Guard::Isolates must restore (0, 1) rather than the self-loop.
        let edges = [(0, 0), (0, 1), (1, 2)];
        let scores = [0.5, 0.0, 1.0];
        let strategy = Strategy::Threshold {
            retention_ratio: 0.34, // keeps only (1, 2), leaving node 0 isolated
            keep_lowest: false,
        };
        let res = sparsify(3, &edges, &scores, &strategy, Guard::Isolates).unwrap();
        assert!(
            !res.kept_mask[0],
            "self-loop must not be chosen over real edge"
        );
        assert!(res.kept_mask[1], "real edge (0, 1) must save node 0");
    }
}
