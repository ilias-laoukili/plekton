// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Hyperbolic geometric graph generator (`S^1 / H^2` model) in pure Rust.
//!
//! Implements the exact `S^1` model isomorphic to random geometric graphs in the
//! hyperbolic plane `H^2` (D. Krioukov, F. Papadopoulos, M. Kitsak, A. Vahdat,
//! and M. Boguñá, *"Hyperbolic geometry of complex networks"*, *Physical Review E*
//! 82, 036106, 2010, `doi:10.1103/PhysRevE.82.036106`):
//!
//! - Each node `u` draws an angular coordinate `theta_u ~ U[0, 2π)` and a hidden
//!   degree `kappa_u ~ Pareto(1, gamma - 1)` rescaled to mean `avg_degree`.
//! - Pairs `(u, v)` connect independently with exact probability
//!   `p_uv = 1 / (1 + (R * Δθ_uv / (μ * κ_u * κ_v))^(1 / T))` where `R = N / (2π)`,
//!   `Δθ_uv = π - |π - |θ_u - θ_v||`, and `μ` is calibrated so the expected mean
//!   degree matches `avg_degree`.
//! - Sampling uses an exact `(angular sector × log2-kappa layer)` upper-bound
//!   grid with geometric skip rejection sampling: every pair has its exact
//!   probability `p_uv` without scanning all `O(N^2)` pairs.

use std::f64::consts::{PI, TAU};

use plekton_metrics::count_to_f64;
use rand::Rng;
use rand_distr::{Distribution, Geometric, Pareto};

use crate::{
    sampling::{check_size, seeded_rng},
    SynthGraphError,
};

/// Upper bound on total hyperbolic edges to protect against runaway allocation.
pub const MAX_HYPERBOLIC_EDGES: usize = 50_000_000;

/// Output of [`generate_hyperbolic_core`].
#[derive(Debug, Clone, PartialEq)]
pub struct HyperbolicResult {
    /// Number of nodes `N`.
    pub n_nodes: usize,
    /// Canonical sorted simple undirected edges `(u, v)` with `u < v`.
    pub edges: Vec<(usize, usize)>,
    /// Hyperbolic radial coordinate `r_u >= 0` in `H^2` (smaller = closer to core).
    pub radii: Vec<f64>,
    /// Angular coordinate `theta_u in [0, 2π)` on `S^1`.
    pub angles: Vec<f64>,
    /// Calibrated scale parameter `μ` used in the connection probability.
    pub mu: f64,
}

/// Generate a simple undirected hyperbolic (`S^1 / H^2`) geometric graph.
///
/// * `n_nodes`: number of nodes (`>= 2`).
/// * `avg_degree`: target mean degree (`0 < avg_degree < n_nodes - 1`).
/// * `gamma`: power-law exponent of hidden degrees (`> 2.0`).
/// * `temperature`: geometric temperature `T > 0` (`beta = 1 / T`; `T < 1`
///   produces strong clustering, decreasing strictly as `T` increases).
/// * `seed`: deterministic `ChaCha8Rng` seed (`None` draws from OS entropy).
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] on out-of-range parameters or
/// [`SynthGraphError::GenerationFailed`] if edge count exceeds
/// [`MAX_HYPERBOLIC_EDGES`].
pub fn generate_hyperbolic_core(
    n_nodes: usize,
    avg_degree: f64,
    gamma: f64,
    temperature: f64,
    seed: Option<u64>,
) -> Result<HyperbolicResult, SynthGraphError> {
    check_size("n_nodes", n_nodes)?;
    validate_hyperbolic_inputs(n_nodes, avg_degree, gamma, temperature)?;

    let expected_edges = 0.5 * count_to_f64(n_nodes) * avg_degree;
    if !expected_edges.is_finite() || expected_edges > count_to_f64(MAX_HYPERBOLIC_EDGES) {
        return Err(SynthGraphError::InvalidParameter(format!(
            "projected hyperbolic edge count (~{expected_edges:.0}) exceeds MAX_HYPERBOLIC_EDGES ({MAX_HYPERBOLIC_EDGES})"
        )));
    }

    let mut rng = seeded_rng(seed);
    let angles: Vec<f64> = (0..n_nodes).map(|_| rng.gen::<f64>() * TAU).collect();
    let kappas = draw_hidden_degrees(n_nodes, avg_degree, gamma, &mut rng)?;

    let radius_s1 = count_to_f64(n_nodes) / TAU;
    let beta = 1.0 / temperature;
    let mu = calibrate_mu(&angles, &kappas, avg_degree, radius_s1, beta);

    let edges = sample_hyperbolic_edges(&angles, &kappas, radius_s1, mu, beta, &mut rng)?;

    let kappa_min = kappas
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(1e-300);
    let r_h2 = (2.0 * (count_to_f64(n_nodes) / (PI * mu * kappa_min * kappa_min)).ln()).max(0.0);
    let radii: Vec<f64> = kappas
        .iter()
        .map(|&k| 2.0_f64.mul_add(-(k / kappa_min).ln(), r_h2).max(0.0))
        .collect();

    Ok(HyperbolicResult {
        n_nodes,
        edges,
        radii,
        angles,
        mu,
    })
}

fn validate_hyperbolic_inputs(
    n_nodes: usize,
    avg_degree: f64,
    gamma: f64,
    temperature: f64,
) -> Result<(), SynthGraphError> {
    if n_nodes < 2 {
        return Err(SynthGraphError::InvalidParameter(format!(
            "n_nodes must be >= 2 for hyperbolic graph generation, got {n_nodes}"
        )));
    }
    let max_deg = count_to_f64(n_nodes - 1);
    if !avg_degree.is_finite() || avg_degree <= 0.0 || avg_degree >= max_deg {
        return Err(SynthGraphError::InvalidParameter(format!(
            "avg_degree must be finite and in (0, n_nodes - 1 = {max_deg}), got {avg_degree}"
        )));
    }
    if !gamma.is_finite() || gamma <= 2.0 {
        return Err(SynthGraphError::InvalidParameter(format!(
            "gamma must be finite and > 2.0, got {gamma}"
        )));
    }
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(SynthGraphError::InvalidParameter(format!(
            "temperature must be finite and > 0.0, got {temperature}"
        )));
    }
    Ok(())
}

fn draw_hidden_degrees(
    n_nodes: usize,
    avg_degree: f64,
    gamma: f64,
    rng: &mut impl Rng,
) -> Result<Vec<f64>, SynthGraphError> {
    let pareto = Pareto::new(1.0, gamma - 1.0)
        .map_err(|e| SynthGraphError::InvalidParameter(format!("invalid gamma ({gamma}): {e}")))?;
    let mut raw = Vec::with_capacity(n_nodes);
    let mut max_raw = 0.0_f64;
    for _ in 0..n_nodes {
        let x = pareto.sample(rng);
        if !x.is_finite() || x <= 0.0 {
            return Err(SynthGraphError::GenerationFailed(
                "non-finite Pareto hidden degree draw".to_owned(),
            ));
        }
        if x > max_raw {
            max_raw = x;
        }
        raw.push(x);
    }
    let scaled_sum: f64 = raw.iter().map(|&x| x / max_raw).sum();
    if !scaled_sum.is_finite() || scaled_sum <= 0.0 {
        return Err(SynthGraphError::GenerationFailed(
            "hidden degree normalization failed".to_owned(),
        ));
    }
    let scale = avg_degree * count_to_f64(n_nodes) / scaled_sum;
    for x in &mut raw {
        *x = (*x / max_raw) * scale;
    }
    Ok(raw)
}

#[inline]
fn angular_dist(a: f64, b: f64) -> f64 {
    let diff = (a - b).abs();
    diff.min(TAU - diff)
}

#[inline]
fn connection_prob(dtheta: f64, ku: f64, kv: f64, radius_s1: f64, mu: f64, beta: f64) -> f64 {
    if dtheta <= 0.0 {
        return 1.0;
    }
    let denom = mu * ku * kv;
    if denom <= 0.0 || !denom.is_finite() {
        return 0.0;
    }
    let log_ratio = (radius_s1 * dtheta / denom).ln();
    let exponent = beta * log_ratio;
    if exponent >= 700.0 {
        0.0
    } else if exponent <= -700.0 {
        1.0
    } else {
        1.0 / (1.0 + exponent.exp())
    }
}

/// Calibrate `mu` via deterministic bisection on `ln(mu)` so the finite-`N`
/// expected mean degree matches `avg_degree`.
fn calibrate_mu(angles: &[f64], kappas: &[f64], avg_degree: f64, radius_s1: f64, beta: f64) -> f64 {
    let n = angles.len();
    // Use all nodes for N <= 512, or 256 deterministic strided pivots for larger N.
    let stride = (n / 256).max(1);
    let pivots: Vec<usize> = (0..n).step_by(stride).collect();
    let n_pivots = count_to_f64(pivots.len());

    let expected_deg = |log_mu: f64| -> f64 {
        let mu = log_mu.exp();
        let mut total = 0.0_f64;
        for &u in &pivots {
            let tu = angles[u];
            let ku = kappas[u];
            for v in 0..n {
                if u == v {
                    continue;
                }
                total += connection_prob(
                    angular_dist(tu, angles[v]),
                    ku,
                    kappas[v],
                    radius_s1,
                    mu,
                    beta,
                );
            }
        }
        total / n_pivots
    };

    // Asymptotic starting estimate for beta > 1, fallback 1 / (2π avg_degree) for beta <= 1.
    let mu_init = if beta > 1.01 {
        (beta * (PI / beta).sin() / (TAU * avg_degree)).max(1e-12)
    } else {
        (1.0 / (TAU * avg_degree)).max(1e-12)
    };
    let mut lo = mu_init.ln() - 4.0;
    let mut hi = mu_init.ln() + 4.0;
    while expected_deg(lo) > avg_degree && lo > -200.0 {
        hi = lo;
        lo -= 8.0;
    }
    while expected_deg(hi) < avg_degree && hi < 200.0 {
        lo = hi;
        hi += 8.0;
    }

    for _ in 0..32 {
        let mid = f64::midpoint(lo, hi);
        let deg = expected_deg(mid);
        if deg < avg_degree {
            lo = mid;
        } else {
            hi = mid;
        }
        if (deg - avg_degree).abs() <= 1e-3 * avg_degree {
            return mid.exp();
        }
    }
    f64::midpoint(lo, hi).exp()
}

struct Cell {
    sector: usize,
    nodes: Vec<usize>,
    max_kappa: f64,
}

/// Exact geometric skip rejection sampling over an `(angular sector × log2-kappa)` grid.
fn sample_hyperbolic_edges(
    angles: &[f64],
    kappas: &[f64],
    radius_s1: f64,
    mu: f64,
    beta: f64,
    rng: &mut impl Rng,
) -> Result<Vec<(usize, usize)>, SynthGraphError> {
    let n = angles.len();
    let n_sectors = (n / 16).clamp(1, 256);
    let sector_width = TAU / count_to_f64(n_sectors);

    let kappa_min = kappas
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(1e-300);
    let mut layer_of = vec![0usize; n];
    let mut max_layer = 0usize;
    for (u, &k) in kappas.iter().enumerate() {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "log2(k / kappa_min) is non-negative and clamped to 0..=15"
        )]
        let layer = (k / kappa_min).max(1.0).log2().floor().clamp(0.0, 15.0) as usize;
        layer_of[u] = layer;
        if layer > max_layer {
            max_layer = layer;
        }
    }
    let n_layers = max_layer + 1;

    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); n_sectors * n_layers];
    for u in 0..n {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "angles[u] / sector_width is in [0, n_sectors)"
        )]
        let sec = ((angles[u] / sector_width).floor() as usize).min(n_sectors - 1);
        buckets[sec * n_layers + layer_of[u]].push(u);
    }

    let mut cells: Vec<Cell> = Vec::new();
    for sec in 0..n_sectors {
        for layer in 0..n_layers {
            let nodes = std::mem::take(&mut buckets[sec * n_layers + layer]);
            if !nodes.is_empty() {
                let max_kappa = nodes.iter().map(|&u| kappas[u]).fold(0.0_f64, f64::max);
                cells.push(Cell {
                    sector: sec,
                    nodes,
                    max_kappa,
                });
            }
        }
    }

    let mut edges: Vec<(usize, usize)> = Vec::new();
    for i in 0..cells.len() {
        sample_intra_cell(
            &cells[i], angles, kappas, radius_s1, mu, beta, rng, &mut edges,
        )?;
        for j in (i + 1)..cells.len() {
            let dsec_raw = cells[i].sector.abs_diff(cells[j].sector);
            let dsec = dsec_raw.min(n_sectors - dsec_raw);
            let min_dtheta = if dsec <= 1 {
                0.0
            } else {
                count_to_f64(dsec - 1) * sector_width
            };
            let p_max = connection_prob(
                min_dtheta,
                cells[i].max_kappa,
                cells[j].max_kappa,
                radius_s1,
                mu,
                beta,
            );
            sample_inter_cells(
                &cells[i].nodes,
                &cells[j].nodes,
                p_max,
                angles,
                kappas,
                radius_s1,
                mu,
                beta,
                rng,
                &mut edges,
            )?;
        }
    }

    edges.sort_unstable();
    Ok(edges)
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal intra-cell exact hyperbolic sampler"
)]
fn sample_intra_cell(
    cell: &Cell,
    angles: &[f64],
    kappas: &[f64],
    radius_s1: f64,
    mu: f64,
    beta: f64,
    rng: &mut impl Rng,
    edges: &mut Vec<(usize, usize)>,
) -> Result<(), SynthGraphError> {
    let nodes = &cell.nodes;
    let m = nodes.len();
    for a in 0..m {
        let u = nodes[a];
        for &v in &nodes[(a + 1)..m] {
            let p = connection_prob(
                angular_dist(angles[u], angles[v]),
                kappas[u],
                kappas[v],
                radius_s1,
                mu,
                beta,
            );
            if rng.gen::<f64>() < p {
                edges.push(if u < v { (u, v) } else { (v, u) });
                if edges.len() > MAX_HYPERBOLIC_EDGES {
                    return Err(SynthGraphError::GenerationFailed(format!(
                        "hyperbolic edge count exceeded MAX_HYPERBOLIC_EDGES ({MAX_HYPERBOLIC_EDGES})"
                    )));
                }
            }
        }
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal inter-cell exact skip rejection sampler"
)]
fn sample_inter_cells(
    nodes_a: &[usize],
    nodes_b: &[usize],
    p_max: f64,
    angles: &[f64],
    kappas: &[f64],
    radius_s1: f64,
    mu: f64,
    beta: f64,
    rng: &mut impl Rng,
    edges: &mut Vec<(usize, usize)>,
) -> Result<(), SynthGraphError> {
    if !(p_max > 0.0 && p_max.is_finite()) {
        return Ok(());
    }
    let na = nodes_a.len();
    let nb = nodes_b.len();
    if na == 0 || nb == 0 {
        return Ok(());
    }

    if p_max >= 1.0 {
        for &u in nodes_a {
            for &v in nodes_b {
                let p = connection_prob(
                    angular_dist(angles[u], angles[v]),
                    kappas[u],
                    kappas[v],
                    radius_s1,
                    mu,
                    beta,
                );
                if rng.gen::<f64>() < p {
                    edges.push(if u < v { (u, v) } else { (v, u) });
                    if edges.len() > MAX_HYPERBOLIC_EDGES {
                        return Err(SynthGraphError::GenerationFailed(format!(
                            "hyperbolic edge count exceeded MAX_HYPERBOLIC_EDGES ({MAX_HYPERBOLIC_EDGES})"
                        )));
                    }
                }
            }
        }
        return Ok(());
    }

    if (1.0 - p_max).to_bits() == 1.0_f64.to_bits() {
        return Ok(());
    }
    let Ok(geom) = Geometric::new(p_max) else {
        return Ok(());
    };
    let total = (na as u64) * (nb as u64);
    let nb_u64 = nb as u64;
    let mut idx = geom.sample(rng);
    while idx < total {
        let ia = usize::try_from(idx / nb_u64).unwrap_or(na - 1);
        let ib = usize::try_from(idx % nb_u64).unwrap_or(nb - 1);
        let u = nodes_a[ia];
        let v = nodes_b[ib];
        let p_actual = connection_prob(
            angular_dist(angles[u], angles[v]),
            kappas[u],
            kappas[v],
            radius_s1,
            mu,
            beta,
        );
        if rng.gen::<f64>() * p_max < p_actual {
            edges.push(if u < v { (u, v) } else { (v, u) });
            if edges.len() > MAX_HYPERBOLIC_EDGES {
                return Err(SynthGraphError::GenerationFailed(format!(
                    "hyperbolic edge count exceeded MAX_HYPERBOLIC_EDGES ({MAX_HYPERBOLIC_EDGES})"
                )));
            }
        }
        let step = geom.sample(rng);
        match idx.checked_add(1).and_then(|val| val.checked_add(step)) {
            Some(next) => idx = next,
            None => break,
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use plekton_metrics::clustering::compute_clustering_coefficient;

    use super::*;

    #[test]
    fn hyperbolic_clustering_decreases_with_temperature_and_preserves_mean_degree() {
        let cold = generate_hyperbolic_core(400, 8.0, 2.5, 0.2, Some(7)).unwrap();
        let cold2 = generate_hyperbolic_core(400, 8.0, 2.5, 0.2, Some(7)).unwrap();
        assert_eq!(cold, cold2);
        assert!(cold.edges.iter().all(|&(u, v)| u < v && v < 400));

        let hot = generate_hyperbolic_core(400, 8.0, 2.5, 1.5, Some(7)).unwrap();
        let deg_cold = 2.0 * count_to_f64(cold.edges.len()) / 400.0;
        let deg_hot = 2.0 * count_to_f64(hot.edges.len()) / 400.0;
        assert!(
            (6.5..=9.5).contains(&deg_cold),
            "expected mean degree near 8.0 (cold), got {deg_cold}"
        );
        assert!(
            (6.5..=9.5).contains(&deg_hot),
            "expected mean degree near 8.0 (hot), got {deg_hot}"
        );

        let cc_cold = compute_clustering_coefficient(400, &cold.edges).unwrap();
        let cc_hot = compute_clustering_coefficient(400, &hot.edges).unwrap();
        assert!(
            cc_cold > 0.4 && cc_cold > 3.0 * cc_hot,
            "cold hyperbolic graph should have much higher clustering: cold={cc_cold}, hot={cc_hot}"
        );
    }

    #[test]
    fn hyperbolic_rejects_invalid_parameters() {
        assert!(generate_hyperbolic_core(1, 0.5, 2.5, 0.3, Some(1)).is_err());
        assert!(generate_hyperbolic_core(10, 9.0, 2.5, 0.3, Some(1)).is_err());
        assert!(generate_hyperbolic_core(10, 2.0, 2.0, 0.3, Some(1)).is_err());
        assert!(generate_hyperbolic_core(10, 2.0, 2.5, 0.0, Some(1)).is_err());
        assert!(generate_hyperbolic_core(10, f64::NAN, 2.5, 0.3, Some(1)).is_err());
    }
}
