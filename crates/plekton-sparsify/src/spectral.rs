// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Spectral graph sparsification with unbiased edge reweighting (Spielman–Srivastava, 2011).
//!
//! Reference:
//! D. A. Spielman and N. Srivastava, "Graph Sparsification by Effective Resistances",
//! *SIAM Journal on Computing*, 40(6), 1913–1926, 2011.
//! DOI: `10.1137/080734029`.
//!
//! Each edge `e = (u, v)` with weight `w_e > 0` has statistical leverage score
//! `ℓ_e = w_e · R̃_e`, where `R̃_e` is its approximate effective resistance
//! computed from stream 0 of `ChaCha8Rng::seed_from_u64(config.seed)`. Edges are
//! then sampled from stream 1 and **reweighted** so that `E[L_sparse] = L`
//! exactly:
//!
//! - [`SpectralMode::Independent`] (Bernoulli): selects `c > 0` by bisection so
//!   `Σ_e min(1, c · ℓ_e) = retention_ratio · E`, keeps each edge independently
//!   with probability `p_e = min(1, c · ℓ_e)`, and reweights kept edges to
//!   `w'_e = w_e / p_e`.
//! - [`SpectralMode::WithReplacement`]: draws `q` edges i.i.d. with probability
//!   `p_e = ℓ_e / Σ ℓ`, keeps edges drawn `k_e ≥ 1` times, and reweights them to
//!   `w'_e = k_e · w_e / (q · p_e)`.

use std::sync::atomic::Ordering;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::{
    approx_er::{approx_er_leverages_weighted, ApproxErConfig, ApproxErDiagnostics},
    SparsifyError,
};

/// Most with-replacement draws [`sparsify_spectral`] accepts, unless the graph has
/// more edges: each draw takes tens of nanoseconds, so an unbounded `n_samples`
/// could run for hours.
pub const MAX_SPECTRAL_SAMPLES: usize = 100_000_000;

/// Sampling rule for [`sparsify_spectral`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpectralMode {
    /// Independent Bernoulli inclusion with `p_e = min(1, c · w_e · R̃_e)` and
    /// unbiased reweighting `w'_e = w_e / p_e`.
    #[default]
    Independent,
    /// `q` independent draws with replacement proportional to `w_e · R̃_e`,
    /// accumulating multiplicities into `w'_e = k_e · w_e / (q · p_e)`.
    /// When `n_samples` is `None`, defaults to `max(1, floor(retention_ratio * E))`;
    /// an explicit one must not exceed the larger of [`MAX_SPECTRAL_SAMPLES`] and `E`.
    WithReplacement {
        /// Optional explicit number of i.i.d. draws `q`.
        n_samples: Option<usize>,
    },
}

/// Outcome of [`sparsify_spectral`].
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralSparsifyResult {
    /// Retained edges, a subset of the input in original order.
    pub kept_edges: Vec<(usize, usize)>,
    /// Boolean keep-mask aligned with the input `edges` slice.
    pub kept_mask: Vec<bool>,
    /// Unbiased reweighted positive weights aligned with `kept_edges`.
    pub kept_weights: Vec<f64>,
    /// Solver convergence diagnostics from the effective-resistance pass.
    pub diagnostics: ApproxErDiagnostics,
}

/// Solve `Σ_e min(1, c · ℓ_e) = target` for `c > 0` by bisection on positive leverages.
fn solve_bernoulli_scale(leverages: &[f64], target: f64) -> f64 {
    let min_pos = leverages
        .iter()
        .copied()
        .filter(|&l| l > 0.0)
        .fold(f64::INFINITY, f64::min);
    if !min_pos.is_finite() || target <= 0.0 {
        return 0.0;
    }
    let eval = |c: f64| -> f64 { leverages.iter().map(|&l| (c * l).min(1.0)).sum() };
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let upper_cap = (1.0 / min_pos).min(f64::MAX / 4.0);
    if eval(hi) < target {
        while eval(hi) < target && hi < upper_cap {
            lo = hi;
            let next = hi * 2.0;
            if !next.is_finite() {
                hi = upper_cap;
                break;
            }
            hi = next.min(upper_cap);
        }
    } else {
        while hi > f64::MIN_POSITIVE && eval(hi * 0.5) >= target {
            hi *= 0.5;
        }
    }
    for _ in 0..64 {
        let mid = f64::midpoint(lo, hi);
        if eval(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi)
}

fn sample_independent(
    edges: &[(usize, usize)],
    weights: Option<&[f64]>,
    leverages: &[f64],
    retention_ratio: f64,
    rng: &mut ChaCha8Rng,
) -> (Vec<(usize, usize)>, Vec<bool>, Vec<f64>) {
    let n_edges = edges.len();
    let mut kept_mask = vec![false; n_edges];
    let mut kept_edges = Vec::new();
    let mut kept_weights = Vec::new();
    let input_weight = |i: usize| weights.map_or(1.0, |w| w[i]);

    if (retention_ratio - 1.0).abs() <= f64::EPSILON {
        for (i, &edge) in edges.iter().enumerate() {
            if edge.0 == edge.1 {
                continue;
            }
            kept_mask[i] = true;
            kept_edges.push(edge);
            kept_weights.push(input_weight(i));
        }
        return (kept_edges, kept_mask, kept_weights);
    }

    let n_active = leverages.iter().filter(|&&l| l > 0.0).count();
    if n_active == 0 {
        return (kept_edges, kept_mask, kept_weights);
    }
    let target = retention_ratio * plekton_metrics::count_to_f64(n_active);
    let c = solve_bernoulli_scale(leverages, target);
    for (i, &edge) in edges.iter().enumerate() {
        let raw_prob = c * leverages[i];
        let prob = if raw_prob.is_finite() {
            raw_prob.min(1.0)
        } else {
            0.0
        };
        if prob > 0.0 && (prob >= 1.0 || rng.gen::<f64>() < prob) {
            kept_mask[i] = true;
            kept_edges.push(edge);
            kept_weights.push(input_weight(i) / prob);
        }
    }
    (kept_edges, kept_mask, kept_weights)
}

fn sample_with_replacement(
    edges: &[(usize, usize)],
    weights: Option<&[f64]>,
    leverages: &[f64],
    retention_ratio: f64,
    n_samples: Option<usize>,
    rng: &mut ChaCha8Rng,
) -> (Vec<(usize, usize)>, Vec<bool>, Vec<f64>) {
    let n_edges = edges.len();
    let mut kept_mask = vec![false; n_edges];
    let mut kept_edges = Vec::new();
    let mut kept_weights = Vec::new();
    let active_indices: Vec<usize> = leverages
        .iter()
        .enumerate()
        .filter_map(|(i, &l)| (l > 0.0).then_some(i))
        .collect();
    if active_indices.is_empty() {
        return (kept_edges, kept_mask, kept_weights);
    }

    let q = n_samples
        .unwrap_or_else(|| crate::num_to_keep(active_indices.len(), retention_ratio).max(1));

    // Accumulate unnormalised prefix sums so float drift never piles onto the last edge.
    let mut cdf = Vec::with_capacity(active_indices.len());
    let mut acc = 0.0_f64;
    for &idx in &active_indices {
        acc += leverages[idx];
        cdf.push(acc);
    }
    let total_lev = acc;
    if total_lev <= 0.0 || !total_lev.is_finite() {
        return (kept_edges, kept_mask, kept_weights);
    }

    let mut counts = vec![0usize; n_edges];
    let last_slot = active_indices.len().saturating_sub(1);
    let stop = plekton_metrics::stop::flag();
    for _ in (0..q).take_while(|_| !stop.load(Ordering::Relaxed)) {
        let u: f64 = rng.gen::<f64>() * total_lev;
        let slot = cdf.partition_point(|&val| val <= u).min(last_slot);
        counts[active_indices[slot]] += 1;
    }

    let q_f64 = plekton_metrics::count_to_f64(q);
    for &i in &active_indices {
        let cnt = counts[i];
        if cnt > 0 {
            let w_i = weights.map_or(1.0, |w| w[i]);
            let p_e = leverages[i] / total_lev;
            kept_mask[i] = true;
            kept_edges.push(edges[i]);
            kept_weights.push(plekton_metrics::count_to_f64(cnt) * w_i / (q_f64 * p_e));
        }
    }
    (kept_edges, kept_mask, kept_weights)
}

/// Perform Spielman–Srivastava spectral sparsification with unbiased edge reweighting.
///
/// Uses stream 0 of `ChaCha8Rng::seed_from_u64(config.seed)` for the effective
/// resistance projection and stream 1 for edge sampling.
///
/// # Errors
/// Returns [`SparsifyError::InvalidRatio`], [`SparsifyError::InvalidSampleCount`],
/// [`SparsifyError::TooManySamples`], [`SparsifyError::InvalidWeight`] if a
/// reweighted edge weight does not fit in an `f64`, or any error propagated from
/// [`crate::approx_er::approx_er_scores_weighted`].
pub fn sparsify_spectral(
    n_nodes: usize,
    edges: &[(usize, usize)],
    weights: Option<&[f64]>,
    retention_ratio: f64,
    mode: SpectralMode,
    config: &ApproxErConfig,
) -> Result<SpectralSparsifyResult, SparsifyError> {
    if !retention_ratio.is_finite() || retention_ratio <= 0.0 || retention_ratio > 1.0 {
        return Err(SparsifyError::InvalidRatio(retention_ratio));
    }
    if mode == (SpectralMode::WithReplacement { n_samples: Some(0) }) {
        return Err(SparsifyError::InvalidSampleCount(0));
    }
    if let SpectralMode::WithReplacement { n_samples: Some(q) } = mode {
        let max = MAX_SPECTRAL_SAMPLES.max(edges.len());
        if q > max {
            return Err(SparsifyError::TooManySamples { n_samples: q, max });
        }
    }

    // Compute leverages ℓ_e = w_e · R̃_e directly in each connected component's
    // local weight scale so multi-component graphs spanning 600+ orders of magnitude
    // (e.g. 1e-200 beside 1e200) never underflow or overflow.
    let (leverages, diagnostics) = approx_er_leverages_weighted(n_nodes, edges, weights, config)?;
    if edges.is_empty() {
        return Ok(SpectralSparsifyResult {
            kept_edges: Vec::new(),
            kept_mask: Vec::new(),
            kept_weights: Vec::new(),
            diagnostics,
        });
    }

    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    rng.set_stream(1);

    let (kept_edges, kept_mask, kept_weights) = match mode {
        SpectralMode::Independent => {
            sample_independent(edges, weights, &leverages, retention_ratio, &mut rng)
        }
        SpectralMode::WithReplacement { n_samples } => sample_with_replacement(
            edges,
            weights,
            &leverages,
            retention_ratio,
            n_samples,
            &mut rng,
        ),
    };
    if !kept_weights.iter().all(|w| w.is_finite()) {
        let largest = weights.map_or(1.0, |ws| ws.iter().copied().fold(0.0_f64, f64::max));
        return Err(SparsifyError::InvalidWeight(largest));
    }

    Ok(SpectralSparsifyResult {
        kept_edges,
        kept_mask,
        kept_weights,
        diagnostics,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unwrap keeps test assertions terse")]
mod tests {
    use super::*;

    fn complete_graph(n: usize) -> Vec<(usize, usize)> {
        let mut edges = Vec::new();
        for u in 0..n {
            for v in (u + 1)..n {
                edges.push((u, v));
            }
        }
        edges
    }

    fn laplacian_quad(edges: &[(usize, usize)], weights: Option<&[f64]>, x: &[f64]) -> f64 {
        edges
            .iter()
            .enumerate()
            .map(|(i, &(u, v))| {
                let w = weights.map_or(1.0, |ws| ws[i]);
                let d = x[u] - x[v];
                w * d * d
            })
            .sum()
    }

    #[test]
    fn with_replacement_refuses_draws_above_the_cap() {
        // B7: n_samples was unbounded, so 10^12 draws blocked for hours.
        let edges = complete_graph(4);
        let mode = SpectralMode::WithReplacement {
            n_samples: Some(MAX_SPECTRAL_SAMPLES + 1),
        };
        let err = sparsify_spectral(4, &edges, None, 0.5, mode, &ApproxErConfig::default());
        assert!(matches!(
            err,
            Err(SparsifyError::TooManySamples { max, .. }) if max == MAX_SPECTRAL_SAMPLES
        ));
    }

    #[test]
    fn spectral_sparsify_preserves_laplacian_quadratic_form_in_expectation() {
        let n = 24;
        let edges = complete_graph(n);
        let x: Vec<f64> = (0..n)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let exact = laplacian_quad(&edges, None, &x);

        let mut mean_indep = 0.0;
        let mut mean_repl = 0.0;
        let trials = 30usize;
        for seed in 0..trials {
            let cfg = ApproxErConfig {
                epsilon: 0.2,
                seed: seed as u64,
                max_dim: Some(64),
                ..ApproxErConfig::default()
            };
            let res_i =
                sparsify_spectral(n, &edges, None, 0.4, SpectralMode::Independent, &cfg).unwrap();
            assert_eq!(res_i.kept_edges.len(), res_i.kept_weights.len());
            assert!(res_i.kept_weights.iter().all(|&w| w.is_finite() && w > 0.0));
            mean_indep += laplacian_quad(&res_i.kept_edges, Some(&res_i.kept_weights), &x);

            let res_r = sparsify_spectral(
                n,
                &edges,
                None,
                0.4,
                SpectralMode::WithReplacement { n_samples: None },
                &cfg,
            )
            .unwrap();
            mean_repl += laplacian_quad(&res_r.kept_edges, Some(&res_r.kept_weights), &x);
        }
        let trials_f64 = plekton_metrics::count_to_f64(trials);
        mean_indep /= trials_f64;
        mean_repl /= trials_f64;
        assert!(
            ((mean_indep - exact) / exact).abs() < 0.08,
            "independent mean {mean_indep} drifted from exact {exact}"
        );
        assert!(
            ((mean_repl - exact) / exact).abs() < 0.08,
            "with-replacement mean {mean_repl} drifted from exact {exact}"
        );
    }

    #[test]
    fn ratio_one_keeps_all_weights_unchanged() {
        let edges = [(0, 1), (1, 2), (0, 2)];
        let weights = [0.5, 2.0, 3.5];
        let res = sparsify_spectral(
            3,
            &edges,
            Some(&weights),
            1.0,
            SpectralMode::Independent,
            &ApproxErConfig::default(),
        )
        .unwrap();
        assert_eq!(res.kept_edges, edges);
        assert_eq!(res.kept_weights, weights);
    }

    #[test]
    fn bernoulli_scale_solves_both_small_and_large_scales_and_validates_ratios() {
        // Large scale c > 4 exercises repeated hi *= 2.0 doubling.
        let small_levs = [0.05, 0.05, 0.1, 0.2];
        let target_hi = 3.0;
        let c_hi = solve_bernoulli_scale(&small_levs, target_hi);
        let sum_hi: f64 = small_levs.iter().map(|&l| (c_hi * l).min(1.0)).sum();
        assert!(c_hi > 4.0, "expected c_hi > 4, got {c_hi}");
        assert!((sum_hi - target_hi).abs() < 1e-9);

        // Small scale c < 0.5 exercises bisection below 1.0.
        let large_levs = [0.8, 0.9, 0.7, 0.6];
        let target_lo = 1.2;
        let c_lo = solve_bernoulli_scale(&large_levs, target_lo);
        let sum_lo: f64 = large_levs.iter().map(|&l| (c_lo * l).min(1.0)).sum();
        assert!(c_lo < 0.5, "expected c_lo < 0.5, got {c_lo}");
        assert!((sum_lo - target_lo).abs() < 1e-9);

        // Ratio validation catches NaN, <= 0, and > 1 independently.
        let edges = [(0, 1), (1, 2), (0, 2)];
        let cfg = ApproxErConfig::default();
        for bad in [f64::NAN, 0.0, -0.5, 1.5] {
            assert!(matches!(
                sparsify_spectral(3, &edges, None, bad, SpectralMode::Independent, &cfg),
                Err(SparsifyError::InvalidRatio(_))
            ));
        }

        // Weighted unbiasedness: weighted Laplacian quadratic form preserved in expectation
        // and expected retained count tracks retention_ratio * E.
        let n = 12;
        let k_edges = complete_graph(n);
        let weights: Vec<f64> = (0..k_edges.len())
            .map(|i| 0.1_f64.mul_add(plekton_metrics::count_to_f64(i % 7), 0.5))
            .collect();
        let x: Vec<f64> = (0..n)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let exact = laplacian_quad(&k_edges, Some(&weights), &x);

        let mut mean_q_indep = 0.0;
        let mut mean_kept_indep = 0.0;
        let mut mean_q_repl = 0.0;
        let trials = 60usize;
        for seed in 0..trials {
            let c = ApproxErConfig {
                epsilon: 0.15,
                seed: 100 + seed as u64,
                max_dim: Some(128),
                ..ApproxErConfig::default()
            };
            let ri = sparsify_spectral(
                n,
                &k_edges,
                Some(&weights),
                0.35,
                SpectralMode::Independent,
                &c,
            )
            .unwrap();
            mean_q_indep += laplacian_quad(&ri.kept_edges, Some(&ri.kept_weights), &x);
            mean_kept_indep += plekton_metrics::count_to_f64(ri.kept_edges.len());

            let rr = sparsify_spectral(
                n,
                &k_edges,
                Some(&weights),
                0.35,
                SpectralMode::WithReplacement { n_samples: None },
                &c,
            )
            .unwrap();
            mean_q_repl += laplacian_quad(&rr.kept_edges, Some(&rr.kept_weights), &x);
        }
        let tf = plekton_metrics::count_to_f64(trials);
        mean_q_indep /= tf;
        mean_kept_indep /= tf;
        mean_q_repl /= tf;
        let expected_kept = 0.35 * plekton_metrics::count_to_f64(k_edges.len());
        assert!(((mean_q_indep - exact) / exact).abs() < 0.08);
        assert!(((mean_q_repl - exact) / exact).abs() < 0.08);
        assert!(
            ((mean_kept_indep - expected_kept) / expected_kept).abs() < 0.12,
            "mean_kept_indep={mean_kept_indep}, expected={expected_kept}"
        );
    }

    #[test]
    fn self_loops_are_excluded_and_tiny_leverages_do_not_stall_bisection() {
        let tiny_levs = [1e-22, 1e-22, 1e-22, 1e-22];
        let c = solve_bernoulli_scale(&tiny_levs, 2.0);
        let achieved: f64 = tiny_levs.iter().map(|&l| (c * l).min(1.0)).sum();
        assert!((achieved - 2.0).abs() < 1e-6, "achieved={achieved}, c={c}");

        // Self-loops in head and tail positions must never be kept or steal CDF mass.
        let edges = [(0, 0), (0, 1), (1, 2), (0, 2), (2, 2)];
        let cfg = ApproxErConfig {
            seed: 9,
            max_dim: Some(64),
            ..ApproxErConfig::default()
        };
        let r1 = sparsify_spectral(3, &edges, None, 1.0, SpectralMode::Independent, &cfg).unwrap();
        assert!(!r1.kept_mask[0] && !r1.kept_mask[4]);
        assert!(r1.kept_mask[1] && r1.kept_mask[2] && r1.kept_mask[3]);

        let rw = sparsify_spectral(
            3,
            &edges,
            None,
            0.5,
            SpectralMode::WithReplacement {
                n_samples: Some(20),
            },
            &cfg,
        )
        .unwrap();
        assert!(!rw.kept_mask[0] && !rw.kept_mask[4]);
        assert_ne!(rw.kept_edges.len(), 0);
    }

    #[test]
    fn spectral_handles_extreme_weights_and_sub_2_minus_64_bernoulli_scale() {
        // Tiny sub-normal-adjacent weights (1e-309) and huge weights (1e308) must both
        // yield scale-invariant finite positive kept weights without NaN/Inf/zero collapse.
        let tri = [(0, 1), (1, 2), (0, 2)];
        let cfg = ApproxErConfig {
            seed: 11,
            max_dim: Some(64),
            ..ApproxErConfig::default()
        };
        for scale in [1e-300_f64, 1e308_f64] {
            let weights = [scale, scale, scale];
            let res = sparsify_spectral(
                3,
                &tri,
                Some(&weights),
                1.0,
                SpectralMode::Independent,
                &cfg,
            )
            .unwrap();
            assert_eq!(res.kept_edges.len(), 3);
            assert!(
                res.kept_weights.iter().all(|&w| w.is_finite() && w > 0.0),
                "scale={scale}: got {:?}",
                res.kept_weights
            );
        }

        // solve_bernoulli_scale when target needs c < 2^-64: huge leverages.
        let huge_levs = [1e25, 1e25, 1e25, 1e25];
        let c = solve_bernoulli_scale(&huge_levs, 2.0);
        let achieved: f64 = huge_levs.iter().map(|&l| (c * l).min(1.0)).sum();
        assert!(
            (achieved - 2.0).abs() < 1e-6,
            "sub-2^-64 scale failed: achieved={achieved}, c={c}"
        );
    }

    #[test]
    fn weights_that_overflow_once_reweighted_are_refused() {
        let edges = complete_graph(12);
        let weights = vec![1e308; edges.len()];
        let cfg = ApproxErConfig::default();
        for mode in [
            SpectralMode::Independent,
            SpectralMode::WithReplacement { n_samples: None },
        ] {
            assert_eq!(
                sparsify_spectral(12, &edges, Some(&weights), 0.3, mode, &cfg),
                Err(SparsifyError::InvalidWeight(1e308)),
                "{mode:?}"
            );
        }
    }

    #[test]
    fn the_default_number_of_draws_undoes_the_rounding_of_the_ratio() {
        // 100 * 0.29 is just below 29. With equal leverages, a new weight is a multiple of 100 / 29.
        let edges: Vec<(usize, usize)> = (0..100).map(|i| (i, i + 1)).collect();
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let (_, _, kept) = sample_with_replacement(&edges, None, &[1.0; 100], 0.29, None, &mut rng);
        let least = kept.iter().copied().fold(f64::INFINITY, f64::min);
        assert!((least - 100.0 / 29.0).abs() < 1e-9, "{least}");
    }

    #[test]
    fn with_replacement_tail_edge_sampling_is_unbiased() {
        // Last edge has small leverage compared to earlier edges; unnormalized CDF
        // prefix sum must not drop or over-sample the tail edge.
        let edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)];
        let weights = [100.0, 100.0, 100.0, 100.0, 1.0];
        let x = [0.0, 0.2, 0.5, 0.8, 1.3];
        let exact = laplacian_quad(&edges, Some(&weights), &x);
        let trials = 200usize;
        let mut sum_q = 0.0;
        for seed in 0..trials {
            let cfg = ApproxErConfig {
                epsilon: 0.2,
                seed: 500 + seed as u64,
                max_dim: Some(64),
                ..ApproxErConfig::default()
            };
            let res = sparsify_spectral(
                5,
                &edges,
                Some(&weights),
                0.6,
                SpectralMode::WithReplacement {
                    n_samples: Some(25),
                },
                &cfg,
            )
            .unwrap();
            sum_q += laplacian_quad(&res.kept_edges, Some(&res.kept_weights), &x);
        }
        let mean_q = sum_q / plekton_metrics::count_to_f64(trials);
        assert!(
            ((mean_q - exact) / exact).abs() < 0.12,
            "mean_q={mean_q}, exact={exact}"
        );
    }

    #[test]
    fn spectral_preserves_disconnected_components_with_extreme_weight_gap() {
        // Two disjoint bridge edges separated by 400 orders of magnitude (1e200 vs 1e-200).
        // Both have exact leverage 1.0 and must neither error nor drop the weak component.
        let edges = [(0, 1), (2, 3)];
        let weights = [1e200_f64, 1e-200_f64];
        let cfg = ApproxErConfig {
            seed: 9,
            max_dim: Some(64),
            ..ApproxErConfig::default()
        };
        let (levs, diag) = approx_er_leverages_weighted(4, &edges, Some(&weights), &cfg).unwrap();
        assert!(diag.converged);
        assert!((levs[0] - 1.0).abs() < 0.35, "lev0={}", levs[0]);
        assert!((levs[1] - 1.0).abs() < 0.35, "lev1={}", levs[1]);

        let ind = sparsify_spectral(
            4,
            &edges,
            Some(&weights),
            1.0,
            SpectralMode::Independent,
            &cfg,
        )
        .unwrap();
        assert_eq!(ind.kept_edges.len(), 2);
        assert!(ind.kept_weights.iter().all(|w| w.is_finite() && *w > 0.0));

        let wr = sparsify_spectral(
            4,
            &edges,
            Some(&weights),
            1.0,
            SpectralMode::WithReplacement {
                n_samples: Some(40),
            },
            &cfg,
        )
        .unwrap();
        assert_eq!(wr.kept_edges.len(), 2);
        assert!(wr.kept_weights.iter().all(|w| w.is_finite() && *w > 0.0));
    }
}
