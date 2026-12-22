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

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::{
    approx_er::{approx_er_scores_weighted, ApproxErConfig, ApproxErDiagnostics},
    SparsifyError,
};

/// Most with-replacement draws [`sparsify_spectral`] accepts, unless the graph has
/// more edges: each draw is a few nanoseconds that cannot be interrupted, so an
/// unbounded `n_samples` could block for hours.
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
    let mut hi = 1.0_f64;
    let upper_cap = (1.0 / min_pos).min(f64::MAX / 4.0);
    while eval(hi) < target && hi < upper_cap {
        let next = hi * 2.0;
        if !next.is_finite() {
            hi = upper_cap;
            break;
        }
        hi = next.min(upper_cap);
    }
    let mut lo = 0.0_f64;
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
        let prob = (c * leverages[i]).min(1.0);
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
    let total_lev: f64 = active_indices.iter().map(|&i| leverages[i]).sum();
    if total_lev <= 0.0 {
        return (kept_edges, kept_mask, kept_weights);
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "retention_ratio is in (0, 1] so floored product fits usize"
    )]
    let q = n_samples.unwrap_or_else(|| {
        ((plekton_metrics::count_to_f64(active_indices.len()) * retention_ratio).floor() as usize)
            .max(1)
    });

    let mut cdf = Vec::with_capacity(active_indices.len());
    let mut acc = 0.0_f64;
    for &idx in &active_indices {
        acc += leverages[idx] / total_lev;
        cdf.push(acc);
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }

    let mut counts = vec![0usize; n_edges];
    let last_slot = active_indices.len().saturating_sub(1);
    for _ in 0..q {
        let u: f64 = rng.gen();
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
/// [`SparsifyError::TooManySamples`], or any error propagated from
/// [`approx_er_scores_weighted`].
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

    let er_out = approx_er_scores_weighted(n_nodes, edges, weights, config)?;
    if edges.is_empty() {
        return Ok(SpectralSparsifyResult {
            kept_edges: Vec::new(),
            kept_mask: Vec::new(),
            kept_weights: Vec::new(),
            diagnostics: er_out.diagnostics,
        });
    }

    let leverages: Vec<f64> = er_out
        .scores
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            if edges[i].0 == edges[i].1 {
                0.0
            } else {
                (weights.map_or(1.0, |w| w[i]) * r).max(0.0)
            }
        })
        .collect();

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

    Ok(SpectralSparsifyResult {
        kept_edges,
        kept_mask,
        kept_weights,
        diagnostics: er_out.diagnostics,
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
}
