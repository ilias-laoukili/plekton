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

use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    f64::consts::{PI, TAU},
};

use plekton_metrics::count_to_f64;
use rand::Rng;
use rand_distr::{Distribution, Geometric};

use crate::{
    sampling::{check_size, draw_pareto_scaled, seeded_rng},
    SynthGraphError,
};

/// Upper bound on total hyperbolic edges to protect against runaway allocation.
pub const MAX_HYPERBOLIC_EDGES: usize = 50_000_000;

/// Pivot budget of the `mu` calibration up to 4096 nodes: up to this many nodes
/// every node is a pivot and the expected mean degree is exact. Beyond, the
/// `CALIBRATION_PIVOTS / 8` largest hidden degrees count exactly and strided
/// pivots, weighted, stand for the other nodes. Larger graphs use [`LogProducts`].
const CALIBRATION_PIVOTS: usize = 1024;

/// Grid step of [`LogProducts`], in natural logarithm.
const LOG_STEP: f64 = 1.0 / 128.0;

/// Smallest `ln(mu)` the calibration tries: `mu` stays a positive normal `f64`.
const MIN_LOG_MU: f64 = -708.0;

/// Newton/bisection steps of the calibration once the root is bracketed.
const CALIBRATION_STEPS: usize = 100;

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
/// when no representable `mu` gives the expected mean degree `avg_degree` (a
/// very high `temperature` pulls every `p_uv` towards 1/2), or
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
    let log_mu = calibrate_log_mu(&angles, &kappas, avg_degree, radius_s1, temperature)?;
    let mu = log_mu.exp();

    let edges = sample_hyperbolic_edges(&angles, &kappas, radius_s1, mu, beta, &mut rng)?;

    let kappa_min = kappas
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(1e-300);
    // In logs: N / (pi mu kappa_min^2) overflows when mu is tiny (high temperature).
    let r_h2 = (2.0
        * 2.0_f64.mul_add(
            -kappa_min.ln(),
            count_to_f64(n_nodes).ln() - PI.ln() - log_mu,
        ))
    .max(0.0);
    let radii: Vec<f64> = kappas
        .iter()
        .map(|&k| {
            2.0_f64
                .mul_add(-(k.max(kappa_min) / kappa_min).ln(), r_h2)
                .max(0.0)
        })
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
    if !temperature.is_finite() || temperature <= 0.0 || !(1.0 / temperature).is_finite() {
        return Err(SynthGraphError::InvalidParameter(format!(
            "temperature must be finite and > 0.0 with finite 1/temperature, got {temperature}"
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
    let raw = draw_pareto_scaled(n_nodes, avg_degree, gamma, "gamma", rng)?;
    if raw.iter().any(|&k| !k.is_finite() || k <= 0.0) {
        return Err(SynthGraphError::InvalidParameter(format!(
            "avg_degree ({avg_degree:e}) underflowed hidden degrees to zero"
        )));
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
    if denom <= 0.0 || denom.is_nan() {
        return 0.0;
    }
    if denom.is_infinite() {
        return 1.0;
    }
    link(beta * (radius_s1 * dtheta / denom).ln())
}

/// `1 / (1 + exp(exponent))`, without overflow.
#[inline]
fn link(exponent: f64) -> f64 {
    if exponent >= 700.0 {
        0.0
    } else if exponent <= -700.0 {
        1.0
    } else {
        1.0 / (1.0 + exponent.exp())
    }
}

/// Calibration pivots `(node, weight)`: the weighted sum of their expected
/// degrees estimates the sum over all `N` nodes.
///
/// Every node up to [`CALIBRATION_PIVOTS`] nodes. Beyond, under heavy-tailed
/// hidden degrees the hubs dominate the error of a sample, so the
/// `CALIBRATION_PIVOTS / 8` largest `kappa` (ties to the lower index) count
/// exactly and strided pivots stand for the other nodes. Their common weight is
/// a ratio estimator: the other nodes' total `kappa` over the pivots' total
/// `kappa` (expected degrees grow with `kappa`, so this cancels most of the
/// sampling error of a uniform weight).
fn calibration_pivots(kappas: &[f64]) -> Vec<(usize, f64)> {
    let n = kappas.len();
    if n <= CALIBRATION_PIVOTS {
        return (0..n).map(|u| (u, 1.0)).collect();
    }
    let n_hubs = CALIBRATION_PIVOTS / 8;
    let mut heap = BinaryHeap::with_capacity(n_hubs + 1);
    for (u, k) in kappas.iter().enumerate() {
        // kappa is positive and finite, so its bit pattern orders like its value.
        heap.push(Reverse((k.to_bits(), Reverse(u))));
        if heap.len() > n_hubs {
            heap.pop();
        }
    }
    let mut hubs: Vec<usize> = heap.into_iter().map(|Reverse((_, Reverse(u)))| u).collect();
    hubs.sort_unstable();
    let rest = n - n_hubs;
    let stride = rest.div_ceil(CALIBRATION_PIVOTS - n_hubs);
    // Direct non-hub sum avoids catastrophic cancellation when one hub dominates `sum(kappas)`.
    let mut next_hub = hubs.iter().copied().peekable();
    let mut rest_kappa = 0.0_f64;
    let mut sampled: Vec<usize> = Vec::with_capacity(CALIBRATION_PIVOTS - n_hubs);
    let mut non_hub_idx = 0usize;
    for (u, &k) in kappas.iter().enumerate() {
        if next_hub.next_if_eq(&u).is_some() {
            continue;
        }
        rest_kappa += k;
        if non_hub_idx.is_multiple_of(stride) {
            sampled.push(u);
        }
        non_hub_idx += 1;
    }
    let sampled_kappa: f64 = sampled.iter().map(|&u| kappas[u]).sum();
    let weight = if sampled_kappa > 0.0 {
        rest_kappa / sampled_kappa
    } else {
        count_to_f64(rest) / count_to_f64(sampled.len().max(1))
    };
    hubs.into_iter()
        .map(|u| (u, 1.0))
        .chain(sampled.into_iter().map(|u| (u, weight)))
        .collect()
}

fn eval_degree_and_slope(
    angles: &[f64],
    kappas: &[f64],
    pivots: &[(usize, f64)],
    radius_s1: f64,
    beta: f64,
    log_mu: f64,
) -> (f64, f64) {
    let n = angles.len();
    let n_f = count_to_f64(n);
    let mu = log_mu.exp();
    let (mut total, mut slope) = (0.0_f64, 0.0_f64);
    for &(u, weight) in pivots {
        let (tu, ku) = (angles[u], kappas[u]);
        let (mut deg, mut d_deg) = (0.0_f64, 0.0_f64);
        for v in (0..n).filter(|&v| v != u) {
            let p = connection_prob(
                angular_dist(tu, angles[v]),
                ku,
                kappas[v],
                radius_s1,
                mu,
                beta,
            );
            deg += p;
            d_deg = p.mul_add(1.0 - p, d_deg);
        }
        total = weight.mul_add(deg, total);
        slope = weight.mul_add(d_deg, slope);
    }
    (total / n_f, beta * slope / n_f)
}

/// Ordered pairs of distinct nodes counted by `ln(kappa_u * kappa_v)`, on a grid of
/// [`LOG_STEP`].
///
/// Angles are uniform and independent. A pair therefore links with probability
/// `M(x)`, the mean of `1 / (1 + t^beta)` for `t` in `[0, x]`, where
/// `x = N / (2 mu kappa_u kappa_v)`. All pairs count, at a cost that does not grow with `N`.
struct LogProducts {
    n_nodes: f64,
    /// `ln(kappa_u * kappa_v)` of the first entry of `counts`.
    ln_min: f64,
    counts: Vec<f64>,
}

impl LogProducts {
    fn new(kappas: &[f64]) -> Self {
        let ln_kappa_min = kappas.iter().copied().fold(f64::INFINITY, f64::min).ln();
        let mut nodes: Vec<f64> = Vec::new();
        for kappa in kappas {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "non-negative, and at most 37 / LOG_STEP for a Pareto draw"
            )]
            let bin = ((kappa.ln() - ln_kappa_min) / LOG_STEP).round() as usize;
            if bin >= nodes.len() {
                nodes.resize(bin + 1, 0.0);
            }
            nodes[bin] += 1.0;
        }
        let mut counts = vec![0.0_f64; 2 * nodes.len()];
        for (i, &first) in nodes.iter().enumerate().filter(|&(_, &first)| first > 0.0) {
            for (count, &second) in counts[i..].iter_mut().zip(&nodes) {
                *count = first.mul_add(second, *count);
            }
            // A node does not pair with itself.
            counts[2 * i] -= first;
        }
        Self {
            n_nodes: count_to_f64(kappas.len()),
            ln_min: 2.0 * ln_kappa_min,
            counts,
        }
    }

    /// Expected mean degree and its derivative with respect to `ln(mu)`.
    ///
    /// With `y = ln x`, `dM/dy = link(beta * y) - M`: `M` is an exponential moving average of
    /// the link along `y`, so one sweep towards larger `y` gives it at every grid point.
    fn degree_and_slope(&self, beta: f64, log_mu: f64) -> (f64, f64) {
        // A steeper link would fall between two grid points.
        let beta = beta.min(2.0 / LOG_STEP);
        let ln_x_first = (self.n_nodes / 2.0).ln() - log_mu - self.ln_min;
        let ln_x = |i: usize| count_to_f64(i).mul_add(-LOG_STEP, ln_x_first);
        // Start where the link is still flat: there M is known in closed form.
        let start = ln_x(self.counts.len() - 1).min(-4.0 * (1.0 / beta).min(100.0));
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "non-negative, and at most a few thousand / LOG_STEP"
        )]
        let first = ((ln_x_first - start) / LOG_STEP).ceil() as usize;
        let keep = (-LOG_STEP).exp();
        let mut mean = 1.0 / (1.0 + (beta * (ln_x(first) - LOG_STEP)).exp() / (1.0 + beta));
        let (mut degree, mut slope) = (0.0_f64, 0.0_f64);
        for i in (0..=first).rev() {
            let middle = link(beta * (ln_x(i) - LOG_STEP / 2.0));
            mean = keep.mul_add(mean, (1.0 - keep) * middle);
            if let Some(&count) = self.counts.get(i) {
                degree = count.mul_add(mean, degree);
                slope = count.mul_add(mean - link(beta * ln_x(i)), slope);
            }
        }
        (degree / self.n_nodes, slope / self.n_nodes)
    }
}

/// Calibrate `ln(mu)` so the finite-`N` expected mean degree is `avg_degree`.
///
/// The expected mean degree `S` is summed over [`calibration_pivots`] given the drawn
/// angles, or, above 4096 nodes, over every pair of [`LogProducts`] for uniform angles.
/// The root is bracketed by doubling steps, then refined by Newton steps on `ln S`
/// (nearly linear in `ln mu`), with bisection when a step leaves the bracket.
///
/// # Errors
/// [`SynthGraphError::InvalidParameter`] when `avg_degree` is out of reach for
/// every representable `mu`.
fn calibrate_log_mu(
    angles: &[f64],
    kappas: &[f64],
    avg_degree: f64,
    radius_s1: f64,
    temperature: f64,
) -> Result<f64, SynthGraphError> {
    let n = angles.len();
    let beta = 1.0 / temperature;
    let degree_and_slope: Box<dyn Fn(f64) -> (f64, f64)> = if n > 4096 {
        let products = LogProducts::new(kappas);
        Box::new(move |log_mu| products.degree_and_slope(beta, log_mu))
    } else {
        let pivots = calibration_pivots(kappas);
        Box::new(move |log_mu| {
            eval_degree_and_slope(angles, kappas, &pivots, radius_s1, beta, log_mu)
        })
    };

    // Largest ln(mu) keeping mu * kappa_u * kappa_v finite for every pair.
    let kappa_max = kappas.iter().copied().fold(0.0_f64, f64::max);
    let max_log_mu = 2.0_f64.mul_add(-kappa_max.ln(), 709.0).min(709.0);
    // Asymptotic starting estimate for beta > 1, fallback 1 / (2π avg_degree) for beta <= 1.
    let mu_init = if beta > 1.01 {
        (beta * (PI / beta).sin() / (TAU * avg_degree)).max(1e-12)
    } else {
        (1.0 / (TAU * avg_degree)).max(1e-12)
    };
    let start = mu_init.ln().max(MIN_LOG_MU).min(max_log_mu);
    let out_of_reach = |side: &str, degree: f64| {
        SynthGraphError::InvalidParameter(format!(
            "no mu gives mean degree {avg_degree} with {n} nodes at temperature {temperature:e}: \
             the expected mean degree stays {side} {degree:.6} (a high temperature pulls \
             every connection probability towards 1/2)"
        ))
    };

    let mut lo = (start - 4.0).max(MIN_LOG_MU);
    let mut hi = (start + 4.0).min(max_log_mu);
    let mut s_lo = degree_and_slope(lo).0;
    let mut s_hi;
    let mut step = 8.0;
    if s_lo > avg_degree {
        loop {
            if lo <= MIN_LOG_MU {
                return Err(out_of_reach("above", s_lo));
            }
            (hi, s_hi) = (lo, s_lo);
            lo = (lo - step).max(MIN_LOG_MU);
            step *= 2.0;
            s_lo = degree_and_slope(lo).0;
            if s_lo <= avg_degree {
                break;
            }
        }
    } else {
        s_hi = degree_and_slope(hi).0;
        loop {
            if s_hi >= avg_degree {
                break;
            }
            if hi >= max_log_mu {
                return Err(out_of_reach("below", s_hi));
            }
            (lo, s_lo) = (hi, s_hi);
            hi = (hi + step).min(max_log_mu);
            step *= 2.0;
            s_hi = degree_and_slope(hi).0;
        }
    }

    // First guess: ln S interpolated linearly between the bracket ends.
    let mut log_mu = ((avg_degree.ln() - s_lo.ln()) / (s_hi.ln() - s_lo.ln())).mul_add(hi - lo, lo);
    if !(log_mu > lo && log_mu < hi) {
        log_mu = f64::midpoint(lo, hi);
    }
    for _ in 0..CALIBRATION_STEPS {
        let (degree, slope) = degree_and_slope(log_mu);
        if (degree - avg_degree).abs() <= 1e-4 * avg_degree {
            break;
        }
        if degree < avg_degree {
            lo = log_mu;
        } else {
            hi = log_mu;
        }
        let newton = log_mu + (avg_degree.ln() - degree.ln()) * degree / slope;
        log_mu = if newton > lo && newton < hi {
            newton
        } else {
            f64::midpoint(lo, hi)
        };
        if hi - lo <= 1e-12 * (1.0 + log_mu.abs()) {
            break;
        }
    }
    Ok(log_mu)
}

struct Cell {
    sector: usize,
    nodes: Vec<usize>,
    max_kappa: f64,
}

/// Exact geometric skip rejection sampling over an `(angular sector × log2-kappa)` grid.
fn assign_kappa_layers(kappas: &[f64]) -> (Vec<usize>, usize) {
    let kappa_min = kappas
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
        .max(1e-300);
    let mut layer_of = vec![0usize; kappas.len()];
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
    (layer_of, max_layer + 1)
}

#[inline]
fn sector_of_angle(angle: f64, sector_width: f64, n_sectors: usize) -> usize {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "angle / sector_width is in [0, n_sectors)"
    )]
    let sec = (angle / sector_width).floor() as usize;
    sec.min(n_sectors - 1)
}

fn sample_hyperbolic_edges(
    angles: &[f64],
    kappas: &[f64],
    radius_s1: f64,
    mu: f64,
    beta: f64,
    rng: &mut impl Rng,
) -> Result<Vec<(usize, usize)>, SynthGraphError> {
    let n = angles.len();
    if n > 4096 {
        return sample_hyperbolic_edges_dyadic(angles, kappas, radius_s1, mu, beta, rng);
    }
    let n_sectors = (n / 16).clamp(1, 256);
    let sector_width = TAU / count_to_f64(n_sectors);
    let (layer_of, n_layers) = assign_kappa_layers(kappas);

    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); n_sectors * n_layers];
    for u in 0..n {
        let sec = sector_of_angle(angles[u], sector_width, n_sectors);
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
            &cells[i].nodes,
            angles,
            kappas,
            radius_s1,
            mu,
            beta,
            rng,
            &mut edges,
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

struct DyadicLayerGrid {
    n_sectors: usize,
    sector_width: f64,
    layer_nodes: Vec<Vec<usize>>,
    layer_sec_off: Vec<Vec<usize>>,
    layer_max_k: Vec<f64>,
}

fn build_dyadic_layer_grid(angles: &[f64], kappas: &[f64]) -> DyadicLayerGrid {
    let n = angles.len();
    let n_sectors = (n / 16).max(256);
    let sector_width = TAU / count_to_f64(n_sectors);
    let (layer_of, n_layers) = assign_kappa_layers(kappas);

    let mut layer_nodes: Vec<Vec<usize>> = vec![Vec::new(); n_layers];
    let mut layer_sec_off: Vec<Vec<usize>> = vec![vec![0usize; n_sectors + 1]; n_layers];
    let mut layer_max_k = vec![0.0_f64; n_layers];
    let mut sec_of = vec![0usize; n];
    for u in 0..n {
        let sec = sector_of_angle(angles[u], sector_width, n_sectors);
        sec_of[u] = sec;
        let l = layer_of[u];
        layer_sec_off[l][sec + 1] += 1;
        if kappas[u] > layer_max_k[l] {
            layer_max_k[l] = kappas[u];
        }
    }
    for l in 0..n_layers {
        let mut acc = 0usize;
        for c in &mut layer_sec_off[l] {
            acc += *c;
            *c = acc;
        }
        layer_nodes[l] = vec![0usize; acc];
    }
    let mut cursor = layer_sec_off.clone();
    for u in 0..n {
        let l = layer_of[u];
        let s = sec_of[u];
        let pos = cursor[l][s];
        layer_nodes[l][pos] = u;
        cursor[l][s] = pos + 1;
    }

    DyadicLayerGrid {
        n_sectors,
        sector_width,
        layer_nodes,
        layer_sec_off,
        layer_max_k,
    }
}

/// Subquadratic `O(N log^2 N + E)` dyadic angular-band exact hyperbolic sampler for `N > 4096`.
///
/// Partitions each kappa layer into `S = max(256, N / 16)` angular sectors and groups
/// non-adjacent sectors into `O(log S)` dyadic angular-distance bands `[2..4), [4..8), ...`
/// so each pair of sectors is visited once in geometric-skip time rather than `O(N^2)`.
fn sample_hyperbolic_edges_dyadic(
    angles: &[f64],
    kappas: &[f64],
    radius_s1: f64,
    mu: f64,
    beta: f64,
    rng: &mut impl Rng,
) -> Result<Vec<(usize, usize)>, SynthGraphError> {
    let grid = build_dyadic_layer_grid(angles, kappas);
    let n_sectors = grid.n_sectors;
    let sector_width = grid.sector_width;
    let layer_nodes = &grid.layer_nodes;
    let layer_sec_off = &grid.layer_sec_off;
    let layer_max_k = &grid.layer_max_k;
    let n_layers = layer_nodes.len();

    let mut edges: Vec<(usize, usize)> = Vec::new();
    let max_dsec = n_sectors / 2;

    for l1 in 0..n_layers {
        if layer_nodes[l1].is_empty() {
            continue;
        }
        for l2 in l1..n_layers {
            if layer_nodes[l2].is_empty() {
                continue;
            }
            let same_layer = l1 == l2;
            let k1 = layer_max_k[l1];
            let k2 = layer_max_k[l2];

            for s1 in 0..n_sectors {
                let a = &layer_nodes[l1][layer_sec_off[l1][s1]..layer_sec_off[l1][s1 + 1]];
                if a.is_empty() {
                    continue;
                }
                // dsec == 0: same sector.
                if same_layer {
                    sample_intra_cell(a, angles, kappas, radius_s1, mu, beta, rng, &mut edges)?;
                } else {
                    let b = &layer_nodes[l2][layer_sec_off[l2][s1]..layer_sec_off[l2][s1 + 1]];
                    sample_inter_cells(
                        a, b, 1.0, angles, kappas, radius_s1, mu, beta, rng, &mut edges,
                    )?;
                }

                // Walk clockwise (and counterclockwise when l1 != l2) in dyadic bands
                // of sector distance so every unordered pair is sampled exactly once.
                let dirs: &[bool] = if same_layer { &[true] } else { &[true, false] };
                for &cw in dirs {
                    let mut dist_lo = 1usize;
                    while dist_lo <= max_dsec {
                        let dist_hi = if dist_lo == 1 {
                            1
                        } else {
                            (dist_lo * 2 - 1).min(max_dsec)
                        };
                        // For even `n_sectors`, distance `n_sectors / 2` is its own opposite:
                        // only include it for `s1 < n_sectors / 2` when `same_layer`, and only
                        // in the clockwise direction when `!same_layer`.
                        let eff_hi = if n_sectors.is_multiple_of(2) && dist_hi == max_dsec {
                            if (same_layer && s1 >= max_dsec) || (!same_layer && !cw) {
                                dist_hi.saturating_sub(1)
                            } else {
                                dist_hi
                            }
                        } else {
                            dist_hi
                        };
                        if dist_lo <= eff_hi {
                            let min_dtheta = if dist_lo <= 1 {
                                0.0
                            } else {
                                count_to_f64(dist_lo - 1) * sector_width
                            };
                            let p_max = connection_prob(min_dtheta, k1, k2, radius_s1, mu, beta);
                            // Contiguous sector ranges on the circle (at most 2 spans if wrapping).
                            let (raw_start, raw_end) = if cw {
                                (s1 + dist_lo, s1 + eff_hi + 1)
                            } else {
                                (s1 + n_sectors - eff_hi, s1 + n_sectors - dist_lo + 1)
                            };
                            let s_a = raw_start % n_sectors;
                            let len = raw_end - raw_start;
                            let first_len = len.min(n_sectors - s_a);
                            let b1 = &layer_nodes[l2]
                                [layer_sec_off[l2][s_a]..layer_sec_off[l2][s_a + first_len]];
                            sample_inter_cells(
                                a, b1, p_max, angles, kappas, radius_s1, mu, beta, rng, &mut edges,
                            )?;
                            if first_len < len {
                                let rem = len - first_len;
                                let b2 =
                                    &layer_nodes[l2][layer_sec_off[l2][0]..layer_sec_off[l2][rem]];
                                sample_inter_cells(
                                    a, b2, p_max, angles, kappas, radius_s1, mu, beta, rng,
                                    &mut edges,
                                )?;
                            }
                        }
                        dist_lo = if dist_lo == 1 { 2 } else { dist_lo * 2 };
                    }
                }
            }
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
    nodes: &[usize],
    angles: &[f64],
    kappas: &[f64],
    radius_s1: f64,
    mu: f64,
    beta: f64,
    rng: &mut impl Rng,
    edges: &mut Vec<(usize, usize)>,
) -> Result<(), SynthGraphError> {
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
                edges.push(plekton_kernels::canonical::canon_edge(u, v));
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
                    edges.push(plekton_kernels::canonical::canon_edge(u, v));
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
            edges.push(plekton_kernels::canonical::canon_edge(u, v));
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
    fn hyperbolic_calibrates_mu_below_the_old_search_bound() {
        // T = 80 needs ln(mu) near -300; the search used to stop at -200 and overshoot.
        let hot = generate_hyperbolic_core(200, 4.0, 2.5, 80.0, Some(3)).unwrap();
        assert!(hot.mu.ln() < -200.0, "mu = {}", hot.mu);
        let deg = 2.0 * count_to_f64(hot.edges.len()) / 200.0;
        assert!((3.0..=5.0).contains(&deg), "mean degree {deg}");
    }

    #[test]
    fn hyperbolic_refuses_a_temperature_no_mu_can_calibrate() {
        let err = generate_hyperbolic_core(100, 4.0, 2.5, 1e300, Some(1)).unwrap_err();
        assert!(
            matches!(&err, SynthGraphError::InvalidParameter(msg) if msg.contains("no mu gives")),
            "{err}"
        );
    }

    #[test]
    fn hyperbolic_rejects_invalid_parameters() {
        assert!(generate_hyperbolic_core(1, 0.5, 2.5, 0.3, Some(1)).is_err());
        assert!(generate_hyperbolic_core(10, 9.0, 2.5, 0.3, Some(1)).is_err());
        assert!(generate_hyperbolic_core(10, 2.0, 2.0, 0.3, Some(1)).is_err());
        assert!(generate_hyperbolic_core(10, 2.0, 2.5, 0.0, Some(1)).is_err());
        assert!(generate_hyperbolic_core(10, f64::NAN, 2.5, 0.3, Some(1)).is_err());
        // Subnormal avg_degree where kappas underflow to 0 must error cleanly instead of panicking.
        assert!(generate_hyperbolic_core(10, 1e-320, 2.5, 0.3, Some(1)).is_err());
    }

    #[test]
    fn hyperbolic_large_n_heavy_tail_calibrates_accurately() {
        // N = 5000 crosses both the 4096 calibration threshold and the dyadic sampler threshold.
        let res = generate_hyperbolic_core(5000, 6.0, 2.3, 0.4, Some(42)).unwrap();
        let mean_deg = 2.0 * count_to_f64(res.edges.len()) / 5000.0;
        assert!(
            (4.5..=7.5).contains(&mean_deg),
            "expected mean degree near 6.0 for N=5000 heavy-tail, got {mean_deg}"
        );
        assert!(res.radii.iter().all(|&r| r.is_finite()));
    }

    #[test]
    fn hyperbolic_large_graphs_reach_their_mean_degree() {
        let mean_degree = |gamma: f64, temperature: f64, seed: u64| {
            let graph = generate_hyperbolic_core(20_000, 10.0, gamma, temperature, Some(seed));
            2.0 * count_to_f64(graph.unwrap().edges.len()) / 20_000.0
        };
        // The second has a link narrower than the calibration grid; in the third the degrees
        // are so even that the grid ends before the link flattens.
        for (gamma, temperature, seeds) in [(2.5, 0.3, 0..8), (2.5, 1e-4, 0..2), (6.0, 0.3, 0..2)] {
            for seed in seeds {
                let mean = mean_degree(gamma, temperature, seed);
                assert!(
                    (mean - 10.0).abs() < 0.15,
                    "gamma = {gamma}, T = {temperature}, seed {seed}: mean degree {mean}"
                );
            }
        }
    }
}
