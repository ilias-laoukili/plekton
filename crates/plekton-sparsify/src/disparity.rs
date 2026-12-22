// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Disparity filter backbone extraction for weighted undirected graphs.
//!
//! Reference:
//! M. Á. Serrano, M. Boguñá, and A. Vespignani, "Extracting the multiscale
//! backbone of complex weighted networks", *Proceedings of the National Academy
//! of Sciences (PNAS)*, 106(16), 6483–6488, 2009.
//! DOI: `10.1073/pnas.0808904106`.
//!
//! Under the uniform null model on a node `i` of degree `k_i > 1` and strength
//! `s_i = Σ_{j∈N(i)} w_{ij}`, the probability that a normalised edge weight
//! `p_{ij} = w_{ij} / s_i` is at least as large by chance is
//! `α_{ij} = (1 - p_{ij})^{k_i - 1}`. An edge `(i, j)` gets two-endpoint
//! p-value `p_e = min(α_{ij}, α_{ji})` (degree-1 endpoints contribute `1.0`)
//! and is retained when its p-value (optionally adjusted for multiple testing)
//! falls strictly below `alpha`.

use std::cmp::Ordering;

use plekton_metrics::count_to_f64;

use crate::{check_edge_bounds, SparsifyError};

/// Multiple-testing correction applied across the `m` edge p-values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MultipleTestingCorrection {
    /// Raw edge p-values `min(α_{ij}, α_{ji}) < alpha` (original Serrano et al. rule).
    #[default]
    None,
    /// Bonferroni family-wise error control: `p_adj = min(1, m · p_e)`.
    Bonferroni,
    /// Benjamini–Hochberg false discovery rate (FDR) step-up adjustment.
    BenjaminiHochberg,
}

/// Outcome of [`disparity_filter`].
#[derive(Debug, Clone, PartialEq)]
pub struct DisparityResult {
    /// Retained edges, a subset of the input in original order.
    pub kept_edges: Vec<(usize, usize)>,
    /// Boolean keep-mask aligned with `edges`.
    pub kept_mask: Vec<bool>,
    /// Raw two-endpoint edge p-values `min(α_{ij}, α_{ji})`.
    pub p_values: Vec<f64>,
    /// Multiple-testing adjusted p-values (equal to `p_values` when correction is `None`).
    pub adjusted_p_values: Vec<f64>,
}

/// Compute Serrano–Boguñá–Vespignani disparity filter p-values and backbone mask.
///
/// # Errors
/// - [`SparsifyError::InvalidAlpha`] if `alpha` is not finite or not in `(0, 1]`.
/// - [`SparsifyError::WeightsLengthMismatch`] if `weights.len() != edges.len()`.
/// - [`SparsifyError::InvalidWeight`] if any weight is non-finite or `<= 0`.
/// - [`SparsifyError::EdgeOutOfRange`] if any endpoint `>= n_nodes`.
pub fn disparity_filter(
    n_nodes: usize,
    edges: &[(usize, usize)],
    weights: &[f64],
    alpha: f64,
    correction: MultipleTestingCorrection,
) -> Result<DisparityResult, SparsifyError> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha > 1.0 {
        return Err(SparsifyError::InvalidAlpha(alpha));
    }
    if weights.len() != edges.len() {
        return Err(SparsifyError::WeightsLengthMismatch {
            weights: weights.len(),
            edges: edges.len(),
        });
    }
    check_edge_bounds(n_nodes, edges)?;
    for &w in weights {
        if !w.is_finite() || w <= 0.0 {
            return Err(SparsifyError::InvalidWeight(w));
        }
    }

    let n_edges = edges.len();
    if n_edges == 0 {
        return Ok(DisparityResult {
            kept_edges: Vec::new(),
            kept_mask: Vec::new(),
            p_values: Vec::new(),
            adjusted_p_values: Vec::new(),
        });
    }

    // Track each node's degree, maximum incident weight (and the edge index
    // achieving it), and the scaled sum of all *other* incident weights so
    // neither `f64::MAX` sums nor `1 - w/s` near 1.0 lose precision or overflow.
    let mut degree = vec![0usize; n_nodes];
    let mut max_w = vec![0.0_f64; n_nodes];
    let mut max_edge = vec![usize::MAX; n_nodes];
    for (idx, (&(u, v), &w)) in edges.iter().zip(weights.iter()).enumerate() {
        if u == v {
            continue;
        }
        degree[u] += 1;
        degree[v] += 1;
        if w > max_w[u] {
            max_w[u] = w;
            max_edge[u] = idx;
        }
        if w > max_w[v] {
            max_w[v] = w;
            max_edge[v] = idx;
        }
    }
    let mut rest_scaled = vec![0.0_f64; n_nodes];
    for (idx, (&(u, v), &w)) in edges.iter().zip(weights.iter()).enumerate() {
        if u == v {
            continue;
        }
        if idx != max_edge[u] {
            rest_scaled[u] += w / max_w[u];
        }
        if idx != max_edge[v] {
            rest_scaled[v] += w / max_w[v];
        }
    }

    let endpoint_alpha = |node: usize, edge_idx: usize, w: f64| -> f64 {
        let k = degree[node];
        if k <= 1 {
            return 1.0;
        }
        let total_scaled = 1.0 + rest_scaled[node];
        let one_minus_p = if edge_idx == max_edge[node] {
            (rest_scaled[node] / total_scaled).clamp(0.0, 1.0)
        } else {
            (1.0 - (w / max_w[node]) / total_scaled).clamp(0.0, 1.0)
        };
        i32::try_from(k - 1).map_or_else(
            |_| one_minus_p.powf(count_to_f64(k - 1)),
            |exp| one_minus_p.powi(exp),
        )
    };

    let p_values: Vec<f64> = edges
        .iter()
        .zip(weights.iter())
        .enumerate()
        .map(|(idx, (&(u, v), &w))| {
            if u == v {
                1.0
            } else {
                endpoint_alpha(u, idx, w).min(endpoint_alpha(v, idx, w))
            }
        })
        .collect();

    let adjusted_p_values = adjust_p_values(&p_values, correction);
    let kept_mask: Vec<bool> = adjusted_p_values.iter().map(|&p| p < alpha).collect();
    let kept_edges = edges
        .iter()
        .zip(&kept_mask)
        .filter_map(|(&e, &keep)| keep.then_some(e))
        .collect();

    Ok(DisparityResult {
        kept_edges,
        kept_mask,
        p_values,
        adjusted_p_values,
    })
}

fn adjust_p_values(p_values: &[f64], correction: MultipleTestingCorrection) -> Vec<f64> {
    let n_edges = p_values.len();
    match correction {
        MultipleTestingCorrection::None => p_values.to_vec(),
        MultipleTestingCorrection::Bonferroni => {
            let m = count_to_f64(n_edges);
            p_values.iter().map(|&p| (p * m).min(1.0)).collect()
        }
        MultipleTestingCorrection::BenjaminiHochberg => {
            let m = count_to_f64(n_edges);
            let mut order: Vec<usize> = (0..n_edges).collect();
            order.sort_by(|&a, &b| {
                p_values[a]
                    .partial_cmp(&p_values[b])
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            });
            let mut adj = vec![1.0_f64; n_edges];
            let mut running_min = 1.0_f64;
            for rank_rev in (0..n_edges).rev() {
                let edge_idx = order[rank_rev];
                let rank = count_to_f64(rank_rev + 1);
                running_min = running_min.min(p_values[edge_idx] * m / rank);
                adj[edge_idx] = running_min.min(1.0);
            }
            adj
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unwrap keeps test assertions terse")]
mod tests {
    use super::*;

    #[test]
    fn disparity_identifies_dominant_star_edge_and_matches_analytic_pvalue() {
        // Hub node 0 connects to 4 leaves with weights [97, 1, 1, 1].
        // For edge 0: p = 97/100 = 0.97, k = 4 -> alpha = (1 - 0.97)^3 = 2.7e-5.
        // For edges 1..4: p = 1/100 = 0.01 -> alpha = 0.99^3 ≈ 0.9703.
        let edges = [(0, 1), (0, 2), (0, 3), (0, 4)];
        let weights = [97.0, 1.0, 1.0, 1.0];

        let raw =
            disparity_filter(5, &edges, &weights, 0.05, MultipleTestingCorrection::None).unwrap();
        assert!((raw.p_values[0] - 0.03_f64.powi(3)).abs() < 1e-12);
        assert!((raw.p_values[1] - 0.99_f64.powi(3)).abs() < 1e-12);
        assert_eq!(raw.kept_mask, vec![true, false, false, false]);

        let bonf = disparity_filter(
            5,
            &edges,
            &weights,
            0.05,
            MultipleTestingCorrection::Bonferroni,
        )
        .unwrap();
        let expected_adj = 4.0 * 0.03_f64.powi(3);
        assert!((bonf.adjusted_p_values[0] - expected_adj).abs() < 1e-12);
        assert_eq!(bonf.kept_mask, vec![true, false, false, false]);

        let bh = disparity_filter(
            5,
            &edges,
            &weights,
            0.05,
            MultipleTestingCorrection::BenjaminiHochberg,
        )
        .unwrap();
        assert_eq!(bh.kept_mask, vec![true, false, false, false]);
        assert!((bh.adjusted_p_values[0] - expected_adj).abs() < 1e-12);
    }

    #[test]
    fn rejects_invalid_alpha_and_weights() {
        let edges = [(0, 1)];
        assert!(disparity_filter(2, &edges, &[1.0], 0.0, MultipleTestingCorrection::None).is_err());
        assert!(disparity_filter(2, &edges, &[1.0], 1.5, MultipleTestingCorrection::None).is_err());
        assert!(
            disparity_filter(2, &edges, &[0.0], 0.05, MultipleTestingCorrection::None).is_err()
        );
        assert!(
            disparity_filter(2, &edges, &[-1.0], 0.05, MultipleTestingCorrection::None).is_err()
        );

        // Near f64::MAX weights must not overflow strength to +inf.
        let star = [(0, 1), (0, 2), (0, 3)];
        let huge = [1e308, 1e308, 1e308];
        let res = disparity_filter(4, &star, &huge, 0.5, MultipleTestingCorrection::None).unwrap();
        let expected = (2.0_f64 / 3.0).powi(2);
        for &p in &res.p_values {
            assert!((p - expected).abs() < 1e-12, "got {p}, expected {expected}");
        }
    }

    #[test]
    fn disparity_handles_target_hub_bh_multi_rank_and_alpha_boundaries() {
        // Reversed star where target endpoint v = 4 is the hub (exercises all v-side stats).
        let edges = [(0, 4), (1, 4), (2, 4), (3, 4)];
        let weights = [1.0, 97.0, 1.0, 1.0];
        let raw =
            disparity_filter(5, &edges, &weights, 0.05, MultipleTestingCorrection::None).unwrap();
        assert!((raw.p_values[1] - 0.03_f64.powi(3)).abs() < 1e-12);
        assert!((raw.p_values[0] - 0.99_f64.powi(3)).abs() < 1e-12);
        assert_eq!(raw.kept_mask, vec![false, true, false, false]);

        // Strict `< alpha` boundary and `alpha == 1.0` validity.
        let p_dom = raw.p_values[1];
        let at_exact =
            disparity_filter(5, &edges, &weights, p_dom, MultipleTestingCorrection::None).unwrap();
        assert!(!at_exact.kept_mask[1]);
        let at_one =
            disparity_filter(5, &edges, &weights, 1.0, MultipleTestingCorrection::None).unwrap();
        assert!(at_one.kept_mask.iter().all(|&k| k));

        // Two hubs with two significant edges -> BH divides rank-2 p-value by rank 2 (not * 2).
        let two_hubs = [
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (5, 6),
            (5, 7),
            (5, 8),
            (5, 9),
        ];
        let two_weights = [97.0, 1.0, 1.0, 1.0, 95.0, 1.0, 1.0, 2.0];
        let bh = disparity_filter(
            10,
            &two_hubs,
            &two_weights,
            0.05,
            MultipleTestingCorrection::BenjaminiHochberg,
        )
        .unwrap();
        let p_rank2 = (4.0_f64 / 99.0).powi(3);
        let expected_rank2 = p_rank2 * 8.0 / 2.0;
        assert!(
            (bh.adjusted_p_values[4] - expected_rank2).abs() < 1e-12,
            "got {}, expected {expected_rank2}",
            bh.adjusted_p_values[4]
        );
    }
}
