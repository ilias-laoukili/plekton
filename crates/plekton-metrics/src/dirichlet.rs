// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Dirichlet energy of node features on an undirected (optionally weighted) graph.
//!
//! For an undirected graph with positive edge weights `w_{uv}` (default `1.0`)
//! and node feature matrix `X ∈ ℝ^{N × F}`, the unnormalized Dirichlet energy is
//!
//! ```text
//! E(X) = tr(Xᵀ L_w X) = Σ_{{u,v} ∈ E} w_{uv} ‖x_u − x_v‖₂²
//!      = (1/2) Σ_{i,j} W_{ij} ‖x_i − x_j‖₂²,
//! ```
//!
//! and the degree-normalized Dirichlet energy (symmetric normalized Laplacian
//! `L_sym = I − D_w^{-1/2} W D_w^{-1/2}`) is
//!
//! ```text
//! E_norm(X) = tr(Xᵀ L_sym X) = Σ_{{u,v} ∈ E} w_{uv} ‖x_u / √d_u − x_v / √d_v‖₂²,
//! ```
//!
//! where `d_u = Σ_{v ∈ N(u)} w_{uv}` is the weighted degree of node `u`.
//! Low Dirichlet energy indicates smooth (or over-smoothed) node representations.

use std::fmt;

/// Input validation errors for [`dirichlet_energy`].
#[derive(Debug, Clone, PartialEq)]
pub enum DirichletError {
    /// Feature dimension was zero.
    ZeroFeatureDim,
    /// `features.len()` did not equal `n_nodes * feat_dim`.
    FeatureLengthMismatch {
        /// Actual slice length supplied.
        actual: usize,
        /// Expected length `n_nodes * feat_dim`.
        expected: usize,
    },
    /// At least one node feature entry was `NaN` or `±Inf`.
    NonFiniteFeature,
    /// `weights.len()` did not match `edges.len()`.
    WeightsLengthMismatch {
        /// Number of weights supplied.
        weights: usize,
        /// Number of edges supplied.
        edges: usize,
    },
    /// An edge weight was non-finite or `<= 0`.
    InvalidWeight(f64),
    /// An edge endpoint lay outside `0..n_nodes`.
    EdgeOutOfRange {
        /// Out-of-range node index.
        node: usize,
        /// Declared node count.
        n_nodes: usize,
    },
}

impl fmt::Display for DirichletError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroFeatureDim => write!(f, "feat_dim must be non-zero"),
            Self::FeatureLengthMismatch { actual, expected } => {
                write!(
                    f,
                    "features length ({actual}) does not match n_nodes * feat_dim ({expected})"
                )
            }
            Self::NonFiniteFeature => {
                write!(
                    f,
                    "features must contain only finite values (no NaN or Inf)"
                )
            }
            Self::WeightsLengthMismatch { weights, edges } => {
                write!(
                    f,
                    "weights length ({weights}) does not match edge count ({edges})"
                )
            }
            Self::InvalidWeight(w) => write!(f, "edge weight must be finite and > 0, got {w}"),
            Self::EdgeOutOfRange { node, n_nodes } => {
                write!(f, "edge references node {node}, outside 0..{n_nodes}")
            }
        }
    }
}

impl std::error::Error for DirichletError {}

/// Compute the (optionally degree-normalized) Dirichlet energy of node features.
///
/// Returns `Ok(None)` when the graph has no non-loop edges (never fabricating
/// `0.0` on an edgeless graph). Self-loops contribute zero to `L_w` and are
/// ignored.
///
/// # Errors
/// Returns [`DirichletError`] if `feat_dim == 0`, `features.len() != n_nodes * feat_dim`,
/// any feature is non-finite (`NaN`/`Inf`), any edge endpoint is `>= n_nodes`, or
/// `weights` has wrong length or non-positive / non-finite entries.
///
/// # Examples
/// ```
/// use plekton_metrics::dirichlet::dirichlet_energy;
///
/// // Single unit edge (0, 1) with features [0.0] and [2.0]: (0 - 2)^2 = 4.0.
/// let e = dirichlet_energy(2, &[(0, 1)], None, &[0.0, 2.0], 1, false).unwrap();
/// assert_eq!(e, Some(4.0));
/// ```
pub fn dirichlet_energy(
    n_nodes: usize,
    edges: &[(usize, usize)],
    weights: Option<&[f64]>,
    features: &[f64],
    feat_dim: usize,
    normalized: bool,
) -> Result<Option<f64>, DirichletError> {
    validate_dirichlet_inputs(n_nodes, edges, weights, features, feat_dim)?;

    let mut non_loop_count = 0usize;
    let node_norm: Option<(Vec<f64>, Vec<f64>)> = if normalized {
        // Track each node's max incident weight `m_u` and scaled degree
        // `s_u = Σ (w_e / m_u)` so `w_e / d_u = (w_e / m_u) / s_u ∈ (0, 1]`
        // never overflows for weights near `f64::MAX` or underflows near `f64::MIN_POSITIVE`.
        let mut max_w = vec![0.0_f64; n_nodes];
        for (i, &(u, v)) in edges.iter().enumerate() {
            if u != v {
                let w = weights.map_or(1.0, |ws| ws[i]);
                if w > max_w[u] {
                    max_w[u] = w;
                }
                if w > max_w[v] {
                    max_w[v] = w;
                }
                non_loop_count += 1;
            }
        }
        let mut scaled_deg = vec![0.0_f64; n_nodes];
        for (i, &(u, v)) in edges.iter().enumerate() {
            if u != v {
                let w = weights.map_or(1.0, |ws| ws[i]);
                scaled_deg[u] += w / max_w[u];
                scaled_deg[v] += w / max_w[v];
            }
        }
        Some((max_w, scaled_deg))
    } else {
        for &(u, v) in edges {
            if u != v {
                non_loop_count += 1;
            }
        }
        None
    };

    if non_loop_count == 0 {
        return Ok(None);
    }

    let mut total = 0.0_f64;
    for (i, &(u, v)) in edges.iter().enumerate() {
        if u == v {
            continue;
        }
        let w = weights.map_or(1.0, |ws| ws[i]);
        let row_u = &features[u * feat_dim..(u + 1) * feat_dim];
        let row_v = &features[v * feat_dim..(v + 1) * feat_dim];
        let edge_term: f64 = node_norm.as_ref().map_or_else(
            || {
                let sq: f64 = row_u
                    .iter()
                    .zip(row_v.iter())
                    .map(|(&xu, &xv)| {
                        let diff = xu - xv;
                        diff * diff
                    })
                    .sum();
                w * sq
            },
            |(max_w, scaled_deg)| {
                let su = ((w / max_w[u]) / scaled_deg[u]).sqrt();
                let sv = ((w / max_w[v]) / scaled_deg[v]).sqrt();
                row_u
                    .iter()
                    .zip(row_v.iter())
                    .map(|(&xu, &xv)| {
                        let diff = xv.mul_add(-sv, xu * su);
                        diff * diff
                    })
                    .sum()
            },
        );
        total += edge_term;
    }

    Ok(Some(total))
}

fn validate_dirichlet_inputs(
    n_nodes: usize,
    edges: &[(usize, usize)],
    weights: Option<&[f64]>,
    features: &[f64],
    feat_dim: usize,
) -> Result<(), DirichletError> {
    if feat_dim == 0 {
        return Err(DirichletError::ZeroFeatureDim);
    }
    let expected = n_nodes.saturating_mul(feat_dim);
    if features.len() != expected {
        return Err(DirichletError::FeatureLengthMismatch {
            actual: features.len(),
            expected,
        });
    }
    if features.iter().any(|v| !v.is_finite()) {
        return Err(DirichletError::NonFiniteFeature);
    }
    for &(u, v) in edges {
        if u >= n_nodes {
            return Err(DirichletError::EdgeOutOfRange { node: u, n_nodes });
        }
        if v >= n_nodes {
            return Err(DirichletError::EdgeOutOfRange { node: v, n_nodes });
        }
    }
    if let Some(ws) = weights {
        if ws.len() != edges.len() {
            return Err(DirichletError::WeightsLengthMismatch {
                weights: ws.len(),
                edges: edges.len(),
            });
        }
        if let Some(&bad) = ws.iter().find(|val| !val.is_finite() || **val <= 0.0) {
            return Err(DirichletError::InvalidWeight(bad));
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unwrap keeps test assertions terse")]
mod tests {
    use super::*;

    #[test]
    fn constant_signal_has_zero_unnormalized_energy() {
        let edges = [(0, 1), (1, 2), (0, 2)];
        let feats = [3.5, -1.0, 3.5, -1.0, 3.5, -1.0];
        let e = dirichlet_energy(3, &edges, None, &feats, 2, false)
            .unwrap()
            .unwrap();
        assert!(e.abs() < 1e-12);
    }

    #[test]
    fn weighted_and_normalized_energy_match_exact_laplacian_trace() {
        // Path 0--1--2 with weights [2.0, 3.0], degrees [2.0, 5.0, 3.0], 1D features [1.0, -1.0, 2.0].
        let edges = [(0, 1), (1, 2)];
        let weights = [2.0, 3.0];
        let feats = [1.0, -1.0, 2.0];

        // Unnormalized: 2*(1 - (-1))^2 + 3*(-1 - 2)^2 = 2*4 + 3*9 = 35.0.
        let raw = dirichlet_energy(3, &edges, Some(&weights), &feats, 1, false)
            .unwrap()
            .unwrap();
        assert!((raw - 35.0).abs() < 1e-12);

        // Normalized: 2*(1/sqrt(2) - (-1)/sqrt(5))^2 + 3*(-1/sqrt(5) - 2/sqrt(3))^2.
        let term1 = 2.0 * (1.0 / 2.0_f64.sqrt() + 1.0 / 5.0_f64.sqrt()).powi(2);
        let term2 = 3.0 * (-1.0 / 5.0_f64.sqrt() - 2.0 / 3.0_f64.sqrt()).powi(2);
        let expected_norm = term1 + term2;
        let norm = dirichlet_energy(3, &edges, Some(&weights), &feats, 1, true)
            .unwrap()
            .unwrap();
        assert!((norm - expected_norm).abs() < 1e-12);
    }

    #[test]
    fn bipartite_alternating_eigenvector_achieves_max_normalized_energy_two() {
        // K_{2,2}: regular degree 2, unit eigenvector [0.5, 0.5, -0.5, -0.5] has L_sym eigenvalue 2.0.
        let edges = [(0, 2), (0, 3), (1, 2), (1, 3)];
        let feats = [0.5, 0.5, -0.5, -0.5];
        let norm = dirichlet_energy(4, &edges, None, &feats, 1, true)
            .unwrap()
            .unwrap();
        assert!((norm - 2.0).abs() < 1e-12);
    }

    #[test]
    fn edgeless_returns_none_and_invalid_inputs_error() {
        assert_eq!(
            dirichlet_energy(3, &[], None, &[1.0, 2.0, 3.0], 1, false).unwrap(),
            None
        );
        assert_eq!(
            dirichlet_energy(2, &[(0, 1)], None, &[f64::NAN, 1.0], 1, false),
            Err(DirichletError::NonFiniteFeature)
        );
        assert_eq!(
            dirichlet_energy(2, &[(0, 1)], Some(&[0.0]), &[1.0, 2.0], 1, false),
            Err(DirichletError::InvalidWeight(0.0))
        );
        assert_eq!(
            dirichlet_energy(2, &[(0, 1)], None, &[], 0, false),
            Err(DirichletError::ZeroFeatureDim)
        );
    }

    #[test]
    fn normalized_energy_is_scale_invariant_at_extreme_weights() {
        let edges = [(0, 1), (0, 2)];
        let feats = [1.0, 2.0, 3.0];
        let unit = dirichlet_energy(3, &edges, None, &feats, 1, true)
            .unwrap()
            .unwrap();
        let tiny = dirichlet_energy(3, &edges, Some(&[1e-309, 1e-309]), &feats, 1, true)
            .unwrap()
            .unwrap();
        let huge = dirichlet_energy(3, &edges, Some(&[1e308, 1e308]), &feats, 1, true)
            .unwrap()
            .unwrap();
        assert!((tiny - unit).abs() < 1e-12, "tiny={tiny}, unit={unit}");
        assert!((huge - unit).abs() < 1e-12, "huge={huge}, unit={unit}");
    }

    #[test]
    fn multif_feature_indexing_and_error_display() {
        // 4 nodes, feat_dim = 3, edges on non-zero node indices (1, 2) and (2, 3)
        // so row slicing `u * feat_dim..(u + 1) * feat_dim` is exercised unambiguously.
        let edges = [(1, 2), (2, 3)];
        let feats = [
            100.0, 200.0, 300.0, // node 0 (isolated)
            1.0, 2.0, 3.0, // node 1
            4.0, 6.0, 3.0, // node 2: ||x1 - x2||^2 = 9 + 16 + 0 = 25
            4.0, 5.0, 7.0, // node 3: ||x2 - x3||^2 = 0 + 1 + 16 = 17
        ];
        let e = dirichlet_energy(4, &edges, None, &feats, 3, false)
            .unwrap()
            .unwrap();
        assert!((e - 42.0).abs() < 1e-12, "got {e}");
        assert_ne!(DirichletError::ZeroFeatureDim.to_string(), "");
    }
}
