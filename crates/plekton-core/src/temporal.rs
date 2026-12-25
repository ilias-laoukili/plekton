// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Deterministic temporal graph generators in pure Rust (`ChaCha8Rng`).
//!
//! Covers the three canonical relational temporal views:
//! 1. **Coupled node signals on a static graph** ([`generate_coupled_signals_core`]):
//!    graph-coupled autoregressive process `X(t+1) = persistence·X(t) + coupling·(D⁻¹W)X(t) + σ·ε(t)`.
//! 2. **Continuous-time interaction events** ([`generate_temporal_events_core`]):
//!    activity-driven blockmodel (Perra et al., *Sci. Rep.* 2, 469, 2012,
//!    doi:10.1038/srep00469) with optional power-law node activity heterogeneity
//!    and univariate exponential-kernel Hawkes self-excitation (Hawkes,
//!    *Biometrika* 58(1), 83–90, 1971, doi:10.1093/biomet/58.1.83) simulated via
//!    Ogata's modified thinning algorithm (Ogata, *IEEE Trans. Inf. Theory*
//!    27(1), 23–31, 1981, doi:10.1109/TIT.1981.1056305), with persistent unique
//!    `event_ids`.
//! 3. **Discrete-time dynamic snapshots** ([`generate_temporal_snapshots_core`]):
//!    Markovian edge formation–dissolution dynamic SBM with exact stationary
//!    density `(p_in, p_out)`, edge persistence `p_stay`, and optional community drift.

use std::collections::HashSet;

use plekton_metrics::{count_to_f64, stop};
use rand::Rng;
use rand_distr::{Distribution, Exp1, Gamma, StandardNormal};

use crate::{
    sampling::{check_size, check_stop, decode_upper_tri, seeded_rng},
    SynthGraphError,
};

/// Hard ceiling on emitted temporal events to protect against runaway `rate * duration`,
/// and on the edges a snapshot sequence is expected to store across all its steps.
pub const MAX_TEMPORAL_EVENTS: usize = 20_000_000;

/// Hard ceiling on the snapshots of a snapshot sequence, checked before anything
/// is allocated.
pub const MAX_SNAPSHOTS: usize = 1_000_000;

/// Output of [`generate_coupled_signals_core`].
#[derive(Debug, Clone, PartialEq)]
pub struct CoupledSignalsResult {
    /// Number of nodes `N`.
    pub n_nodes: usize,
    /// Number of time steps `T`.
    pub n_steps: usize,
    /// Signal dimension `d` per node and step.
    pub n_dims: usize,
    /// Flat row-major `(N, T, d)` signal tensor.
    pub signals_flat: Vec<f64>,
    /// Strictly increasing observation times `0.0, 1.0, ..., (T - 1) as f64`.
    pub times: Vec<f64>,
}

/// Output of [`generate_temporal_events_core`].
#[derive(Debug, Clone, PartialEq)]
pub struct TemporalEventsResult {
    /// Number of nodes `N`.
    pub n_nodes: usize,
    /// Persistent unique event identifiers `0..M`.
    pub event_ids: Vec<i64>,
    /// Timestamped edges `(u, v)` aligned with `event_ids` and `timestamps`.
    pub edges: Vec<(usize, usize)>,
    /// Non-decreasing event timestamps in `[0, duration)`.
    pub timestamps: Vec<f64>,
    /// Community label per node `0..N`.
    pub node_labels: Vec<usize>,
    /// Whether emitted events are directed arcs.
    pub directed: bool,
}

/// Output of [`generate_temporal_snapshots_core`].
#[derive(Debug, Clone, PartialEq)]
pub struct TemporalSnapshotsResult {
    /// Number of nodes `N`.
    pub n_nodes: usize,
    /// Strictly increasing snapshot times `0.0, 1.0, ..., (T - 1) as f64`.
    pub times: Vec<f64>,
    /// Concatenated sorted canonical undirected edges across all snapshots.
    pub edges: Vec<(usize, usize)>,
    /// CSR snapshot offsets of length `T + 1` (`edges[offsets[t]..offsets[t+1]]`).
    pub offsets: Vec<usize>,
    /// Flat row-major `(T, N)` community labels per snapshot.
    pub labels_per_step: Vec<usize>,
}

/// Sizes of `n_communities` groups as equal as possible (same rule as `sbm`).
fn balanced_sizes(n_nodes: usize, n_communities: usize) -> Result<Vec<usize>, SynthGraphError> {
    check_size("n_nodes", n_nodes)?;
    if n_nodes == 0 {
        return Err(SynthGraphError::InvalidParameter(
            "n_nodes must be >= 1".to_owned(),
        ));
    }
    if n_communities == 0 || n_communities > n_nodes {
        return Err(SynthGraphError::InvalidParameter(format!(
            "n_communities must be in 1..={n_nodes}, got {n_communities}"
        )));
    }
    let base = n_nodes / n_communities;
    let rem = n_nodes % n_communities;
    Ok((0..n_communities)
        .map(|c| base + usize::from(c < rem))
        .collect())
}

/// Number of nodes of `block_sizes`, refused when a block is empty or the total is too large.
fn total_block_nodes(block_sizes: &[usize]) -> Result<usize, SynthGraphError> {
    if block_sizes.is_empty() || block_sizes.contains(&0) {
        return Err(SynthGraphError::InvalidParameter(
            "block_sizes must hold at least one block and no empty block".to_owned(),
        ));
    }
    let n_nodes = block_sizes
        .iter()
        .fold(0_usize, |total, &size| total.saturating_add(size));
    check_size("n_nodes", n_nodes)?;
    Ok(n_nodes)
}

/// Label of each node and nodes of each block, blocks holding consecutive node ids.
fn contiguous_blocks(block_sizes: &[usize]) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut labels = Vec::with_capacity(block_sizes.iter().sum());
    let mut blocks = Vec::with_capacity(block_sizes.len());
    for (c, &size) in block_sizes.iter().enumerate() {
        let start = labels.len();
        labels.resize(start + size, c);
        blocks.push((start..start + size).collect());
    }
    (labels, blocks)
}

/// Whether all group sizes are equal, to one node.
fn nearly_equal(block_sizes: &[usize]) -> bool {
    let smallest = block_sizes.iter().min();
    smallest
        .zip(block_sizes.iter().max())
        .is_some_and(|(low, high)| high - low <= 1)
}

/// Probability that a node of each group switches at one step, `prob` on average over the nodes.
///
/// Equal groups all use `prob`. Otherwise it is proportional to the number of nodes outside the
/// group: with the targets of [`switch_communities`], the expected group sizes then never change.
fn leave_probabilities(block_sizes: &[usize], prob: f64) -> Result<Vec<f64>, SynthGraphError> {
    if nearly_equal(block_sizes) {
        return Ok(vec![prob; block_sizes.len()]);
    }
    let n_nodes = count_to_f64(block_sizes.iter().sum());
    let outside: Vec<f64> = block_sizes
        .iter()
        .map(|&size| n_nodes - count_to_f64(size))
        .collect();
    let mean = block_sizes
        .iter()
        .zip(&outside)
        .map(|(&size, &out)| count_to_f64(size) * out)
        .sum::<f64>()
        / n_nodes;
    let limit = mean / outside.iter().copied().fold(0.0, f64::max);
    if prob - limit > 1e-12 {
        return Err(SynthGraphError::InvalidParameter(format!(
            "label_switch_prob ({prob}) is above {limit}, the largest rate this drift model \
             supports for these block_sizes; drop block_sizes for equal groups"
        )));
    }
    Ok(outside.into_iter().map(|out| prob * out / mean).collect())
}

/// Switch each node's community with the probability of its group in `leave`; returns whether any
/// node moved. `home` holds the label of each node in the initial contiguous layout.
///
/// Equal groups are joined uniformly, unequal ones in proportion to their size.
fn switch_communities(
    labels: &mut [usize],
    block_sizes: &[usize],
    leave: &[f64],
    home: &[usize],
    rng: &mut impl Rng,
) -> bool {
    let equal = nearly_equal(block_sizes);
    let mut changed = false;
    for label in labels {
        let own = *label;
        if rng.gen::<f64>() >= leave[own] {
            continue;
        }
        *label = if equal {
            let raw = rng.gen_range(0..block_sizes.len() - 1);
            if raw >= own {
                raw + 1
            } else {
                raw
            }
        } else {
            // The group of a random node outside the own block, in the initial layout.
            let node = rng.gen_range(0..home.len() - block_sizes[own]);
            let start = home.partition_point(|&c| c < own);
            home[if node >= start {
                node + block_sizes[own]
            } else {
                node
            }]
        };
        changed = true;
    }
    changed
}

fn build_signal_in_nbrs(
    n_nodes: usize,
    edges: &[(usize, usize)],
    weights: Option<&[f64]>,
    directed: bool,
) -> (Vec<Vec<(usize, f64)>>, Vec<f64>) {
    let mut in_nbrs: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_nodes];
    let mut deg_sum = vec![0.0_f64; n_nodes];
    for (idx, &(u, v)) in edges.iter().enumerate() {
        if u == v {
            continue;
        }
        let w = weights.map_or(1.0, |ws| ws[idx]);
        if directed {
            in_nbrs[v].push((u, w));
        } else {
            in_nbrs[u].push((v, w));
            in_nbrs[v].push((u, w));
            deg_sum[u] += w;
        }
        deg_sum[v] += w;
    }
    if weights.is_some() {
        for (nbrs, deg) in in_nbrs.iter_mut().zip(deg_sum.iter_mut()) {
            let max_w = nbrs.iter().map(|&(_, w)| w).fold(0.0_f64, f64::max);
            if max_w > 0.0 {
                let scaled_sum: f64 = nbrs.iter().map(|&(_, w)| w / max_w).sum();
                if scaled_sum > 0.0 && scaled_sum.is_finite() {
                    for &mut (_, ref mut w) in nbrs.iter_mut() {
                        *w = (*w / max_w) / scaled_sum;
                    }
                    *deg = 1.0;
                } else {
                    *deg = 0.0;
                }
            } else {
                *deg = 0.0;
            }
        }
    }
    (in_nbrs, deg_sum)
}

/// Generate a graph-coupled multivariate autoregressive signal tensor `(N, T, d)`.
///
/// At `t = 0`, `X_u(0) ~ N(0, I_d)`. For `t = 0..T-1`,
/// `X_u(t+1) = persistence * X_u(t) + coupling * M_u(t) + noise_std * ε_u(t)`,
/// where `M_u(t)` is the weighted mean of neighbours' signals (or `0` for
/// isolated nodes / edgeless graphs).
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] if `n_steps == 0`, `n_dims == 0`,
/// parameters are non-finite, `noise_std < 0`, edges are out of range,
/// `weights` has wrong length or non-positive / non-finite values, or `n_nodes`
/// or the `n_nodes * n_steps * n_dims` tensor exceeds [`MAX_NODES`](crate::MAX_NODES).
#[allow(
    clippy::too_many_arguments,
    reason = "matches the coupled-signal generator parameter surface directly"
)]
pub fn generate_coupled_signals_core(
    n_nodes: usize,
    edges: &[(usize, usize)],
    weights: Option<&[f64]>,
    directed: bool,
    n_steps: usize,
    n_dims: usize,
    coupling: f64,
    persistence: f64,
    noise_std: f64,
    seed: Option<u64>,
) -> Result<CoupledSignalsResult, SynthGraphError> {
    validate_coupled_inputs(
        n_nodes,
        edges,
        weights,
        n_steps,
        n_dims,
        coupling,
        persistence,
        noise_std,
    )?;
    check_size("n_nodes", n_nodes)?;
    check_size("n_steps", n_steps)?;
    let total = n_nodes.saturating_mul(n_steps).saturating_mul(n_dims);
    check_size("signal tensor size n_nodes * n_steps * n_dims", total)?;

    // Build incoming neighbour lists for weighted neighbour averaging.
    // For weighted graphs, pre-normalise each node's incoming weights via max_w so
    // extreme finite weights (1e308 or 1e-320) never overflow deg_sum or diverge.
    let (in_nbrs, deg_sum) = build_signal_in_nbrs(n_nodes, edges, weights, directed);
    let pre_normalised = weights.is_some();

    let mut signals_flat = vec![0.0_f64; total];
    let mut rng = seeded_rng(seed);
    let mut prev = vec![0.0_f64; n_nodes * n_dims];
    let mut next = vec![0.0_f64; n_nodes * n_dims];

    for u in 0..n_nodes {
        for f in 0..n_dims {
            let val: f64 = StandardNormal.sample(&mut rng);
            prev[u * n_dims + f] = val;
            signals_flat[u * n_steps * n_dims + f] = val;
        }
    }

    for t in 1..n_steps {
        for u in 0..n_nodes {
            let recip_deg = if pre_normalised {
                if deg_sum[u] > 0.0 {
                    1.0
                } else {
                    0.0
                }
            } else if deg_sum[u] > 0.0 {
                1.0 / deg_sum[u]
            } else {
                0.0
            };
            for f in 0..n_dims {
                let mut nbr_mean = 0.0_f64;
                if recip_deg > 0.0 {
                    for &(v, w) in &in_nbrs[u] {
                        nbr_mean = w.mul_add(prev[v * n_dims + f], nbr_mean);
                    }
                    if !pre_normalised {
                        nbr_mean *= recip_deg;
                    }
                }
                let eps: f64 = StandardNormal.sample(&mut rng);
                let val = noise_std.mul_add(
                    eps,
                    coupling.mul_add(nbr_mean, persistence * prev[u * n_dims + f]),
                );
                if !val.is_finite() {
                    return Err(SynthGraphError::GenerationFailed(format!(
                        "coupled signal diverged to non-finite value at step {t}; \
                         reduce persistence or coupling"
                    )));
                }
                next[u * n_dims + f] = val;
                signals_flat[(u * n_steps + t) * n_dims + f] = val;
            }
        }
        std::mem::swap(&mut prev, &mut next);
    }

    let times: Vec<f64> = (0..n_steps).map(count_to_f64).collect();
    Ok(CoupledSignalsResult {
        n_nodes,
        n_steps,
        n_dims,
        signals_flat,
        times,
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "validates all coupled-signal inputs in one place"
)]
fn validate_coupled_inputs(
    n_nodes: usize,
    edges: &[(usize, usize)],
    weights: Option<&[f64]>,
    n_steps: usize,
    n_dims: usize,
    coupling: f64,
    persistence: f64,
    noise_std: f64,
) -> Result<(), SynthGraphError> {
    if n_steps == 0 {
        return Err(SynthGraphError::InvalidParameter(
            "n_steps must be >= 1".to_owned(),
        ));
    }
    if n_dims == 0 {
        return Err(SynthGraphError::InvalidParameter(
            "n_dims must be >= 1".to_owned(),
        ));
    }
    if !coupling.is_finite() || !persistence.is_finite() || !noise_std.is_finite() {
        return Err(SynthGraphError::InvalidParameter(
            "coupling, persistence, and noise_std must be finite".to_owned(),
        ));
    }
    if noise_std < 0.0 {
        return Err(SynthGraphError::InvalidParameter(format!(
            "noise_std must be >= 0, got {noise_std}"
        )));
    }
    for &(u, v) in edges {
        if u >= n_nodes || v >= n_nodes {
            return Err(SynthGraphError::InvalidParameter(format!(
                "edge ({u}, {v}) references a node outside 0..{n_nodes}"
            )));
        }
    }
    if let Some(ws) = weights {
        if ws.len() != edges.len() {
            return Err(SynthGraphError::InvalidParameter(format!(
                "weights length ({}) does not match edge count ({})",
                ws.len(),
                edges.len()
            )));
        }
        if let Some(&bad) = ws.iter().find(|v| !v.is_finite() || **v <= 0.0) {
            return Err(SynthGraphError::InvalidParameter(format!(
                "edge weight must be finite and > 0, got {bad}"
            )));
        }
    }
    Ok(())
}

/// Generate a continuous-time blockmodel event stream via an activity-driven
/// Hawkes point process.
///
/// Combines two published point-process mechanisms:
/// - **Activity-Driven Network (ADN)** (Perra, Gonçalves, Pastor-Satorras &
///   Vespignani, *Scientific Reports* 2, 469, 2012, `doi:10.1038/srep00469`):
///   when `activity_exponent = Some(gamma)` (`gamma > 2`), per-node stationary
///   activation rates `a_u` are drawn from a Pareto power law
///   `p(a) ∝ a^(-gamma)` on `[1, ∞)` and rescaled so the population mean equals
///   `rate` exactly. When `None`, every node shares uniform rate `a_u = rate`.
/// - **Univariate exponential-kernel Hawkes process** (Hawkes,
///   *Biometrika* 58(1), 83–90, 1971, `doi:10.1093/biomet/58.1.83`), simulated
///   on `[0, duration)` via Ogata's modified thinning algorithm (Ogata, *IEEE
///   Trans. Inf. Theory* 27(1), 23–31, 1981, `doi:10.1109/TIT.1981.1056305`) in
///   `O(1)` per candidate step:
///   `λ_u(t) = μ_u + x_u · exp(-β t) + Σ_{t_i < t} α · exp(-β (t - t_i))` with
///   branching ratio `η = burstiness ∈ [0, 1)`, baseline `μ_u = a_u · (1 - η)`,
///   excitation jump `α = η · β`, and decay rate
///   `β = hawkes_decay.unwrap_or(10.0 * rate)`. At `burstiness == 0.0`, this
///   reduces to an exact homogeneous Poisson process with rate `a_u`. For
///   `η > 0`, the starting excitation `x_u` is drawn from a Gamma law with the
///   stationary mean `a_u · η` and variance `a_u · η² · β / (2 (1 - η))` (higher
///   moments are approximate), so the mean rate is `a_u` from time 0 on and the
///   count Fano factor tends to `1 / (1 - η)²`.
///
/// Targets stay inside the source's community with probability `homophily`.
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] on out-of-range parameters or
/// [`SynthGraphError::GenerationFailed`] if the event stream exceeds
/// [`MAX_TEMPORAL_EVENTS`].
#[allow(
    clippy::too_many_arguments,
    reason = "matches the continuous-time event generator parameter surface"
)]
pub fn generate_temporal_events_core(
    n_nodes: usize,
    n_communities: usize,
    duration: f64,
    rate: f64,
    homophily: f64,
    burstiness: f64,
    activity_exponent: Option<f64>,
    hawkes_decay: Option<f64>,
    directed: bool,
    seed: Option<u64>,
) -> Result<TemporalEventsResult, SynthGraphError> {
    let block_sizes = balanced_sizes(n_nodes, n_communities)?;
    generate_temporal_events_with_sizes(
        &block_sizes,
        duration,
        rate,
        homophily,
        burstiness,
        activity_exponent,
        hawkes_decay,
        directed,
        seed,
    )
}

/// [`generate_temporal_events_core`] on groups of the given sizes, numbered in that order.
///
/// # Errors
/// The errors of [`generate_temporal_events_core`], and [`SynthGraphError::InvalidParameter`]
/// when `block_sizes` is empty or holds an empty block.
#[allow(
    clippy::too_many_arguments,
    reason = "matches the continuous-time event generator parameter surface"
)]
pub fn generate_temporal_events_with_sizes(
    block_sizes: &[usize],
    duration: f64,
    rate: f64,
    homophily: f64,
    burstiness: f64,
    activity_exponent: Option<f64>,
    hawkes_decay: Option<f64>,
    directed: bool,
    seed: Option<u64>,
) -> Result<TemporalEventsResult, SynthGraphError> {
    let n_nodes = total_block_nodes(block_sizes)?;
    validate_event_inputs(
        n_nodes,
        duration,
        rate,
        homophily,
        burstiness,
        activity_exponent,
        hawkes_decay,
    )?;

    let (node_labels, blocks) = contiguous_blocks(block_sizes);
    if rate == 0.0 {
        return Ok(TemporalEventsResult {
            n_nodes,
            event_ids: Vec::new(),
            edges: Vec::new(),
            timestamps: Vec::new(),
            node_labels,
            directed,
        });
    }

    let expected_events = count_to_f64(n_nodes) * rate * duration;
    if !expected_events.is_finite() || expected_events > count_to_f64(MAX_TEMPORAL_EVENTS) {
        return Err(SynthGraphError::InvalidParameter(format!(
            "expected event count (~{expected_events:.0}) exceeds MAX_TEMPORAL_EVENTS ({MAX_TEMPORAL_EVENTS})"
        )));
    }

    let beta = hawkes_decay.unwrap_or(10.0 * rate);
    if burstiness > 0.0 {
        let alpha = burstiness * beta;
        if !beta.is_finite() || beta <= 0.0 || !alpha.is_finite() {
            return Err(SynthGraphError::InvalidParameter(format!(
                "effective hawkes_decay ({beta}) produces non-finite excitation parameters"
            )));
        }
    }

    let mut rng = seeded_rng(seed);
    let activities = draw_node_activities(n_nodes, rate, activity_exponent, &mut rng)?;

    let mut raw_events: Vec<(f64, usize, usize)> = Vec::new();
    for (u, (&comm_u, &activity)) in node_labels.iter().zip(activities.iter()).enumerate() {
        if burstiness == 0.0 {
            sample_poisson_node_events(
                u,
                comm_u,
                activity,
                duration,
                n_nodes,
                &blocks,
                homophily,
                directed,
                &mut rng,
                &mut raw_events,
            )?;
        } else {
            sample_hawkes_node_events(
                u,
                comm_u,
                activity,
                burstiness,
                beta,
                duration,
                n_nodes,
                &blocks,
                homophily,
                directed,
                &mut rng,
                &mut raw_events,
            )?;
        }
    }

    raw_events.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let m = raw_events.len();
    let mut event_ids = Vec::with_capacity(m);
    let mut edges = Vec::with_capacity(m);
    let mut timestamps = Vec::with_capacity(m);
    for (idx, (ts, u, v)) in raw_events.into_iter().enumerate() {
        let eid = i64::try_from(idx)
            .map_err(|_| SynthGraphError::GenerationFailed("event id overflow".to_owned()))?;
        event_ids.push(eid);
        edges.push((u, v));
        timestamps.push(ts);
    }

    Ok(TemporalEventsResult {
        n_nodes,
        event_ids,
        edges,
        timestamps,
        node_labels,
        directed,
    })
}

fn draw_node_activities(
    n_nodes: usize,
    rate: f64,
    activity_exponent: Option<f64>,
    rng: &mut impl Rng,
) -> Result<Vec<f64>, SynthGraphError> {
    let Some(gamma) = activity_exponent else {
        return Ok(vec![rate; n_nodes]);
    };
    crate::sampling::draw_pareto_scaled(n_nodes, rate, gamma, "activity_exponent", rng)
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal per-node Poisson event sampler"
)]
fn sample_poisson_node_events(
    u: usize,
    comm_u: usize,
    activity: f64,
    duration: f64,
    n_nodes: usize,
    blocks: &[Vec<usize>],
    homophily: f64,
    directed: bool,
    rng: &mut impl Rng,
    raw_events: &mut Vec<(f64, usize, usize)>,
) -> Result<(), SynthGraphError> {
    if activity <= 0.0 {
        return Ok(());
    }
    let mut t = 0.0_f64;
    loop {
        let unit_exp: f64 = Exp1.sample(rng);
        let dt = unit_exp / activity;
        if !dt.is_finite() || dt < 0.0 {
            break;
        }
        t += dt;
        if t >= duration {
            break;
        }
        let v = pick_event_target(u, comm_u, n_nodes, blocks, homophily, rng);
        let pair = if directed || u < v { (u, v) } else { (v, u) };
        raw_events.push((t, pair.0, pair.1));
        if raw_events.len() > MAX_TEMPORAL_EVENTS {
            return Err(SynthGraphError::GenerationFailed(format!(
                "event stream exceeded MAX_TEMPORAL_EVENTS ({MAX_TEMPORAL_EVENTS})"
            )));
        }
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal per-node Ogata-thinned Hawkes event sampler"
)]
fn sample_hawkes_node_events(
    u: usize,
    comm_u: usize,
    activity: f64,
    burstiness: f64,
    beta: f64,
    duration: f64,
    n_nodes: usize,
    blocks: &[Vec<usize>],
    homophily: f64,
    directed: bool,
    rng: &mut impl Rng,
    raw_events: &mut Vec<(f64, usize, usize)>,
) -> Result<(), SynthGraphError> {
    let mu = activity * (1.0 - burstiness);
    let alpha = burstiness * beta;
    let mut t = 0.0_f64;
    // Stationary start: a Gamma law with the stationary mean `a·η` and variance
    // `a·η²·β / (2·(1 - η))` stands in for the exact law, which has no simple sampler.
    // Without a finite draw (a shape or scale that underflows or overflows), the mean is the
    // limit (slow decay) or fades at once (fast decay).
    let mean = activity * burstiness;
    let shape = 2.0 * mu / beta;
    let mut excitation = Gamma::new(shape, mean / shape)
        .map(|law| law.sample(rng))
        .ok()
        .filter(|draw| draw.is_finite())
        .unwrap_or(mean);
    loop {
        let lambda_bar = mu + excitation;
        if !lambda_bar.is_finite() {
            return Err(SynthGraphError::GenerationFailed(
                "Hawkes conditional intensity overflowed f64 (reduce hawkes_decay or burstiness)"
                    .to_owned(),
            ));
        }
        if lambda_bar <= 0.0 {
            break;
        }
        let unit_exp: f64 = Exp1.sample(rng);
        let dt = unit_exp / lambda_bar;
        if !dt.is_finite() || dt < 0.0 {
            break;
        }
        let t_cand = t + dt;
        if t_cand >= duration {
            break;
        }
        let decayed = excitation * (-beta * dt).exp();
        let lambda_cand = mu + decayed;
        t = t_cand;
        if rng.gen::<f64>() * lambda_bar <= lambda_cand {
            excitation = decayed + alpha;
            let v = pick_event_target(u, comm_u, n_nodes, blocks, homophily, rng);
            let pair = if directed || u < v { (u, v) } else { (v, u) };
            raw_events.push((t, pair.0, pair.1));
            if raw_events.len() > MAX_TEMPORAL_EVENTS {
                return Err(SynthGraphError::GenerationFailed(format!(
                    "event stream exceeded MAX_TEMPORAL_EVENTS ({MAX_TEMPORAL_EVENTS})"
                )));
            }
        } else {
            excitation = decayed;
        }
    }
    Ok(())
}

fn validate_event_inputs(
    n_nodes: usize,
    duration: f64,
    rate: f64,
    homophily: f64,
    burstiness: f64,
    activity_exponent: Option<f64>,
    hawkes_decay: Option<f64>,
) -> Result<(), SynthGraphError> {
    if n_nodes < 2 {
        return Err(SynthGraphError::InvalidParameter(
            "n_nodes must be >= 2 for temporal event generation".to_owned(),
        ));
    }
    if !duration.is_finite() || duration <= 0.0 {
        return Err(SynthGraphError::InvalidParameter(format!(
            "duration must be finite and > 0, got {duration}"
        )));
    }
    if !rate.is_finite() || rate < 0.0 {
        return Err(SynthGraphError::InvalidParameter(format!(
            "rate must be finite and >= 0, got {rate}"
        )));
    }
    if !homophily.is_finite() || !(0.0..=1.0).contains(&homophily) {
        return Err(SynthGraphError::InvalidParameter(format!(
            "homophily must be finite and in [0, 1], got {homophily}"
        )));
    }
    if !burstiness.is_finite() || !(0.0..1.0).contains(&burstiness) {
        return Err(SynthGraphError::InvalidParameter(format!(
            "burstiness must be finite and in [0, 1), got {burstiness}"
        )));
    }
    if let Some(gamma) = activity_exponent {
        if !gamma.is_finite() || gamma <= 2.0 {
            return Err(SynthGraphError::InvalidParameter(format!(
                "activity_exponent must be finite and > 2.0, got {gamma}"
            )));
        }
    }
    if let Some(beta) = hawkes_decay {
        if !beta.is_finite() || beta <= 0.0 {
            return Err(SynthGraphError::InvalidParameter(format!(
                "hawkes_decay must be finite and > 0.0, got {beta}"
            )));
        }
    }
    Ok(())
}

fn pick_event_target(
    u: usize,
    comm_u: usize,
    n_nodes: usize,
    blocks: &[Vec<usize>],
    homophily: f64,
    rng: &mut impl Rng,
) -> usize {
    let same_block = &blocks[comm_u];
    let can_intra = same_block.len() > 1;
    let can_inter = blocks.len() > 1;
    let pick_intra = if can_intra && can_inter {
        rng.gen::<f64>() < homophily
    } else {
        can_intra
    };

    if pick_intra {
        loop {
            let cand = same_block[rng.gen_range(0..same_block.len())];
            if cand != u {
                return cand;
            }
        }
    }
    if can_inter {
        // Blocks hold consecutive node ids: skip the source's own block.
        let target = rng.gen_range(0..n_nodes - same_block.len());
        return if target < same_block[0] {
            target
        } else {
            target + same_block.len()
        };
    }
    // Fallback (unreachable when n_nodes >= 2): uniform other node.
    let raw = rng.gen_range(0..(n_nodes - 1));
    if raw >= u {
        raw + 1
    } else {
        raw
    }
}

/// Sample edges inside one block (`nodes`) with probability `p`, inserting into
/// `edge_set` via geometric skipping in `O(1 + expected_edges)` time.
fn sample_intra_block(
    nodes: &[usize],
    prob: f64,
    rng: &mut impl Rng,
    edge_set: &mut HashSet<(usize, usize)>,
) {
    let size = nodes.len();
    if size < 2 || prob <= 0.0 {
        return;
    }
    if prob >= 1.0 {
        for idx_a in 0..size {
            for idx_b in (idx_a + 1)..size {
                let (node_a, node_b) = (nodes[idx_a], nodes[idx_b]);
                edge_set.insert(plekton_kernels::canonical::canon_edge(node_a, node_b));
            }
        }
        return;
    }
    // `1 - p` rounds to 1 for p ≤ 2⁻⁵⁴: `log_q` would be 0, every skip 0 and every
    // pair an edge. A pair probability below machine epsilon draws no edge.
    if (1.0 - prob).to_bits() == 1.0_f64.to_bits() {
        return;
    }
    let total_pairs = size * (size - 1) / 2;
    let log_q = (1.0 - prob).ln();
    let mut pos = 0usize;
    loop {
        let u_rand: f64 = 1.0 - rng.gen::<f64>();
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "geometric skip step is non-negative and bounded by total_pairs"
        )]
        let skip = (u_rand.ln() / log_q).floor() as usize;
        pos = pos.saturating_add(skip);
        if pos >= total_pairs {
            break;
        }
        let Some((row, col)) = decode_upper_tri(pos as u64, size) else {
            break;
        };
        let (node_a, node_b) = (nodes[row], nodes[col]);
        edge_set.insert(plekton_kernels::canonical::canon_edge(node_a, node_b));
        pos += 1;
    }
}

/// Sample edges between two distinct blocks (`block_a`, `block_b`) with
/// probability `p` via geometric skipping.
fn sample_inter_block(
    block_a: &[usize],
    block_b: &[usize],
    p: f64,
    rng: &mut impl Rng,
    edge_set: &mut HashSet<(usize, usize)>,
) {
    let na = block_a.len();
    let nb = block_b.len();
    if na == 0 || nb == 0 || p <= 0.0 {
        return;
    }
    if p >= 1.0 {
        for &u in block_a {
            for &v in block_b {
                edge_set.insert(plekton_kernels::canonical::canon_edge(u, v));
            }
        }
        return;
    }
    // Same `1 - p == 1` guard as in `sample_intra_block`.
    if (1.0 - p).to_bits() == 1.0_f64.to_bits() {
        return;
    }
    let total_pairs = na * nb;
    let log_q = (1.0 - p).ln();
    let mut k = 0usize;
    loop {
        let u_rand: f64 = 1.0 - rng.gen::<f64>();
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "geometric skip step is non-negative and bounded by total_pairs"
        )]
        let skip = (u_rand.ln() / log_q).floor() as usize;
        k = k.saturating_add(skip);
        if k >= total_pairs {
            break;
        }
        let u = block_a[k / nb];
        let v = block_b[k % nb];
        edge_set.insert(plekton_kernels::canonical::canon_edge(u, v));
        k += 1;
    }
}

/// Keep block densities stationary after community switches.
///
/// A pair whose type changed (intra to inter or back) held density `p_old` and
/// must now hold `p_new`. The coupling changes as few pairs as possible: when
/// the density drops, each such edge survives with `p_new / p_old`; when it
/// rises, each such pair gains an edge with `(p_new - p_old) / (1 - p_old)`,
/// and an edge already there stays. `edges` stays sorted.
fn retype_changed_pairs(
    previous: &[usize],
    labels: &[usize],
    n_communities: usize,
    p_in: f64,
    p_out: f64,
    rng: &mut impl Rng,
    edges: &mut Vec<(usize, usize)>,
) {
    let changed = |a: usize, b: usize| (previous[a] == previous[b]) != (labels[a] == labels[b]);
    edges.retain(|&(a, b)| {
        if !changed(a, b) {
            return true;
        }
        let (p_old, p_new) = if labels[a] == labels[b] {
            (p_out, p_in)
        } else {
            (p_in, p_out)
        };
        p_new >= p_old || rng.gen::<f64>() * p_old < p_new
    });

    // The rising side: pairs that became intra when p_in > p_out, else inter.
    let to_intra = p_in > p_out;
    let (p_old, p_new) = if to_intra {
        (p_out, p_in)
    } else {
        (p_in, p_out)
    };
    if p_new <= p_old {
        return;
    }
    let gain = (p_new - p_old) / (1.0 - p_old);
    // Candidates for a switched node u: its new block mates (to intra) or its
    // former block mates (to inter); a pair of two switched nodes is drawn once.
    let side = if to_intra { labels } else { previous };
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n_communities];
    for (v, &c) in side.iter().enumerate() {
        members[c].push(v);
    }
    let mut edge_set: HashSet<(usize, usize)> = edges.iter().copied().collect();
    let mut drawn: HashSet<(usize, usize)> = HashSet::new();
    for u in (0..labels.len()).filter(|&u| previous[u] != labels[u]) {
        drawn.clear();
        sample_inter_block(&[u], &members[side[u]], gain, rng, &mut drawn);
        for &(a, b) in &drawn {
            let v = if a == u { b } else { a };
            let drawn_twice = previous[v] != labels[v] && v < u;
            if v != u && changed(u, v) && !drawn_twice {
                edge_set.insert((a, b));
            }
        }
    }
    *edges = edge_set.into_iter().collect();
    edges.sort_unstable();
}

/// Compute birth probability `p_birth = p * (1 - p_stay) / (1 - p * p_stay)`
/// preserving exact stationary edge density `p` when taking the union of
/// surviving edges (`p_stay`) with freshly sampled edges (`p_birth`).
fn stationary_birth_prob(p: f64, p_stay: f64) -> f64 {
    if p <= 0.0 || p_stay >= 1.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    let denom = p.mul_add(-p_stay, 1.0);
    if denom <= 0.0 {
        return 0.0;
    }
    (p * (1.0 - p_stay) / denom).clamp(0.0, 1.0)
}

/// Validate a snapshot request before anything is allocated: dimensions,
/// probabilities, then the size budget. Refuses more than [`MAX_SNAPSHOTS`]
/// steps, a `(T, N)` label array above [`MAX_NODES`](crate::MAX_NODES), or more
/// than [`MAX_TEMPORAL_EVENTS`] edges expected across all steps (each step holds
/// the stationary densities `p_in`, `p_out` on `block_sizes`).
fn validate_snapshot_request(
    block_sizes: &[usize],
    n_nodes: usize,
    n_steps: usize,
    p_in: f64,
    p_out: f64,
    p_stay: f64,
    label_switch_prob: f64,
) -> Result<(), SynthGraphError> {
    if n_steps == 0 {
        return Err(SynthGraphError::InvalidParameter(
            "n_steps must be >= 1".to_owned(),
        ));
    }
    for (name, val) in [
        ("p_in", p_in),
        ("p_out", p_out),
        ("p_stay", p_stay),
        ("label_switch_prob", label_switch_prob),
    ] {
        if !val.is_finite() || !(0.0..=1.0).contains(&val) {
            return Err(SynthGraphError::InvalidParameter(format!(
                "{name} must be finite and in [0, 1], got {val}"
            )));
        }
    }
    if n_steps > MAX_SNAPSHOTS {
        return Err(SynthGraphError::InvalidParameter(format!(
            "n_steps ({n_steps}) exceeds MAX_SNAPSHOTS ({MAX_SNAPSHOTS})"
        )));
    }
    check_size("n_nodes * n_steps", n_nodes.saturating_mul(n_steps))?;
    let pairs = |size: usize| count_to_f64(size) * count_to_f64(size.saturating_sub(1)) / 2.0;
    let intra: f64 = block_sizes.iter().map(|&size| pairs(size)).sum();
    let inter = pairs(n_nodes) - intra;
    let expected_edges = count_to_f64(n_steps) * p_in.mul_add(intra, p_out * inter);
    if expected_edges > count_to_f64(MAX_TEMPORAL_EVENTS) {
        return Err(SynthGraphError::InvalidParameter(format!(
            "expected snapshot edge count across all steps (~{expected_edges:.0}) exceeds \
             MAX_TEMPORAL_EVENTS ({MAX_TEMPORAL_EVENTS})"
        )));
    }
    Ok(())
}

/// Generate a Markovian formation–dissolution dynamic SBM snapshot sequence.
///
/// At `t = 0`, samples an SBM with `(p_in, p_out)`. At each step `t = 1..n_steps`:
/// 1. Optionally switches each node's community with probability `label_switch_prob`;
///    pairs whose block type (intra/inter) changed are re-coupled to their new
///    density so `(p_in, p_out)` stay stationary.
/// 2. Retains each existing edge independently with probability `p_stay`.
/// 3. Samples newly formed edges via geometric skipping at exact stationary
///    birth probability `p_birth = p * (1 - p_stay) / (1 - p * p_stay)`.
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] on invalid dimensions,
/// out-of-range probabilities, more than [`MAX_SNAPSHOTS`] steps, `n_nodes` or
/// `n_nodes * n_steps` above [`MAX_NODES`](crate::MAX_NODES), or more than
/// [`MAX_TEMPORAL_EVENTS`] edges expected across all steps.
#[allow(
    clippy::too_many_arguments,
    reason = "matches dynamic SBM snapshot generator parameter surface"
)]
pub fn generate_temporal_snapshots_core(
    n_nodes: usize,
    n_communities: usize,
    n_steps: usize,
    p_in: f64,
    p_out: f64,
    p_stay: f64,
    label_switch_prob: f64,
    seed: Option<u64>,
) -> Result<TemporalSnapshotsResult, SynthGraphError> {
    let block_sizes = balanced_sizes(n_nodes, n_communities)?;
    generate_temporal_snapshots_with_sizes(
        &block_sizes,
        n_steps,
        p_in,
        p_out,
        p_stay,
        label_switch_prob,
        seed,
    )
}

/// [`generate_temporal_snapshots_core`] on groups of the given sizes, numbered in that order.
///
/// Under drift the expected group sizes stay `block_sizes`: with unequal sizes a node leaves a
/// small group more often than a large one, and joins a group in proportion to its size.
/// `label_switch_prob` is the average over the nodes.
///
/// # Errors
/// The errors of [`generate_temporal_snapshots_core`], and
/// [`SynthGraphError::InvalidParameter`] when `block_sizes` is empty, holds an empty block, or
/// is too uneven for this drift model at that `label_switch_prob`.
pub fn generate_temporal_snapshots_with_sizes(
    block_sizes: &[usize],
    n_steps: usize,
    p_in: f64,
    p_out: f64,
    p_stay: f64,
    label_switch_prob: f64,
    seed: Option<u64>,
) -> Result<TemporalSnapshotsResult, SynthGraphError> {
    let n_nodes = total_block_nodes(block_sizes)?;
    let n_communities = block_sizes.len();
    validate_snapshot_request(
        block_sizes,
        n_nodes,
        n_steps,
        p_in,
        p_out,
        p_stay,
        label_switch_prob,
    )?;
    let leave = leave_probabilities(block_sizes, label_switch_prob)?;

    let mut rng = seeded_rng(seed);
    let (mut labels, mut blocks) = contiguous_blocks(block_sizes);
    let home = labels.clone();

    let mut current_edges: Vec<(usize, usize)> = Vec::new();
    let mut edge_set: HashSet<(usize, usize)> = HashSet::new();

    // Initial snapshot t = 0.
    for c in 0..n_communities {
        sample_intra_block(&blocks[c], p_in, &mut rng, &mut edge_set);
        if p_out > 0.0 {
            for c2 in (c + 1)..n_communities {
                sample_inter_block(&blocks[c], &blocks[c2], p_out, &mut rng, &mut edge_set);
            }
        }
    }
    current_edges.extend(edge_set.iter().copied());
    current_edges.sort_unstable();

    let mut all_edges: Vec<(usize, usize)> = Vec::new();
    let mut step_counts: Vec<usize> = Vec::with_capacity(n_steps);
    all_edges.extend_from_slice(&current_edges);
    step_counts.push(current_edges.len());

    let mut labels_per_step: Vec<usize> = Vec::with_capacity(n_steps * n_nodes);
    labels_per_step.extend_from_slice(&labels);

    let p_birth_in = stationary_birth_prob(p_in, p_stay);
    let p_birth_out = stationary_birth_prob(p_out, p_stay);

    for _step in 1..n_steps {
        // Optional Markov community drift.
        if label_switch_prob > 0.0 && n_communities > 1 {
            let previous = labels.clone();
            if switch_communities(&mut labels, block_sizes, &leave, &home, &mut rng) {
                for blk in &mut blocks {
                    blk.clear();
                }
                for (u, &c) in labels.iter().enumerate() {
                    blocks[c].push(u);
                }
                retype_changed_pairs(
                    &previous,
                    &labels,
                    n_communities,
                    p_in,
                    p_out,
                    &mut rng,
                    &mut current_edges,
                );
            }
        }

        // Persist existing edges deterministically in sorted order.
        edge_set.clear();
        for &edge in &current_edges {
            if p_stay >= 1.0 || (p_stay > 0.0 && rng.gen::<f64>() < p_stay) {
                edge_set.insert(edge);
            }
        }

        // Sample newly formed edges per block pair.
        for c in 0..n_communities {
            sample_intra_block(&blocks[c], p_birth_in, &mut rng, &mut edge_set);
            if p_birth_out > 0.0 {
                for c2 in (c + 1)..n_communities {
                    sample_inter_block(
                        &blocks[c],
                        &blocks[c2],
                        p_birth_out,
                        &mut rng,
                        &mut edge_set,
                    );
                }
            }
        }

        current_edges.clear();
        current_edges.extend(edge_set.iter().copied());
        current_edges.sort_unstable();

        all_edges.extend_from_slice(&current_edges);
        step_counts.push(current_edges.len());
        labels_per_step.extend_from_slice(&labels);
    }

    let offsets = plekton_kernels::csr::build_csr_offsets(&step_counts).ok_or_else(|| {
        SynthGraphError::InvalidParameter(
            "total temporal snapshot edge count overflows usize".into(),
        )
    })?;
    let times: Vec<f64> = (0..n_steps).map(count_to_f64).collect();
    Ok(TemporalSnapshotsResult {
        n_nodes,
        times,
        edges: all_edges,
        offsets,
        labels_per_step,
    })
}

/// `O(M)` exponential-kernel Hawkes log-likelihood via Ogata's recursion on the window `[0, 1]`,
/// each excitation starting at its stationary mean.
///
/// The node rates come from the same events and absorb part of the bursts. The adjustment of
/// Cox & Reid (1987, `doi:10.1111/j.2517-6161.1987.tb01422.x`) corrects that bias: minus half
/// the log of the information on each rate. That information is the observed one: the one
/// expected of evenly spread events overcorrects when nodes have few events.
fn hawkes_log_likelihood(per_node: &[Vec<f64>], eta: f64, beta: f64) -> f64 {
    let mut ll = 0.0_f64;
    let one_minus_eta = 1.0 - eta;
    let alpha = eta * beta;
    for ts in per_node {
        if ts.is_empty() {
            continue;
        }
        let a_u = count_to_f64(ts.len());
        let mu_u = a_u * one_minus_eta;
        let start = a_u / beta; // stationary mean excitation, in jumps
        let mut fade = (-beta * ts[0]).exp();
        let mut a_rec = start * fade;
        let mut prev_t = ts[0];
        let mut tail_sum = -start * (-beta).exp_m1();
        let mut information = 0.0_f64;
        for (k, &t) in ts.iter().enumerate() {
            if k > 0 {
                let decay = (-beta * (t - prev_t).max(0.0)).exp();
                a_rec = decay * (1.0 + a_rec);
                fade *= decay;
                prev_t = t;
            }
            let lam = alpha.mul_add(a_rec, mu_u);
            if lam <= 0.0 || !lam.is_finite() {
                return f64::NEG_INFINITY;
            }
            ll += lam.ln();
            information += rate_information(a_u, eta.mul_add(fade, one_minus_eta), lam);
            let rem = (1.0 - t).max(0.0);
            tail_sum += -(-beta * rem).exp_m1();
        }
        ll -= 0.5f64.mul_add(information.ln(), eta.mul_add(tail_sum, mu_u));
    }
    ll
}

/// Information that an event of intensity `lam` holds on the rate `rate`, whose weight in
/// `lam` is `weight`; the events of a Poisson node (weight 1, `lam == rate`) add up to 1.
fn rate_information(rate: f64, weight: f64, lam: f64) -> f64 {
    rate * (weight / lam).powi(2)
}

/// Estimate univariate exponential-kernel Hawkes parameters `(burstiness, hawkes_decay)`
/// from a sorted event stream in `O(M)` per likelihood evaluation.
///
/// Maximises Ogata's log-likelihood of a stationary stream, adjusted for the node rates
/// estimated from the same events (Cox & Reid, *J. R. Stat. Soc. B* 49(1), 1–18, 1987,
/// `doi:10.1111/j.2517-6161.1987.tb01422.x`), with BIC model selection against a homogeneous
/// Poisson process (`burstiness = 0.0`, `hawkes_decay = None`). Burstiness is still
/// underestimated when `duration` covers only a few relaxation times
/// `1 / (hawkes_decay · (1 - burstiness))`.
///
/// The burstiness does not depend on the time unit, nor on how many nodes have no event.
/// Fewer than four events, or events all at one instant, give `(0.0, None)`. Several events at
/// one instant mean rounded times: they are spread at random (always the same way) over the step
/// between two instants, and bursts shorter than that step seem to last about as long as it.
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] if lengths mismatch, `duration <= 0`,
/// a node id is out of range, or `duration` is so short that the decay overflows `f64`.
pub fn fit_hawkes_params_core(
    n_nodes: usize,
    sources: &[usize],
    timestamps: &[f64],
    duration: f64,
) -> Result<(f64, Option<f64>), SynthGraphError> {
    check_size("n_nodes", n_nodes)?;
    if sources.len() != timestamps.len() {
        return Err(SynthGraphError::InvalidParameter(format!(
            "sources length ({}) does not match timestamps length ({})",
            sources.len(),
            timestamps.len()
        )));
    }
    if !duration.is_finite() || duration <= 0.0 {
        return Err(SynthGraphError::InvalidParameter(format!(
            "duration must be finite and > 0, got {duration}"
        )));
    }
    if sources.is_empty() {
        return Ok((0.0, None));
    }

    let t0 = timestamps[0];
    if !t0.is_finite() {
        return Err(SynthGraphError::InvalidParameter(format!(
            "non-finite timestamp {t0}"
        )));
    }
    let mut prev_t = t0;
    for (&u, &t) in sources.iter().zip(timestamps.iter()) {
        if u >= n_nodes {
            return Err(SynthGraphError::InvalidParameter(format!(
                "event source {u} outside 0..{n_nodes}"
            )));
        }
        if !t.is_finite() {
            return Err(SynthGraphError::InvalidParameter(format!(
                "non-finite timestamp {t}"
            )));
        }
        if t < prev_t {
            return Err(SynthGraphError::InvalidParameter(format!(
                "timestamps must be non-decreasing ({t} < {prev_t})"
            )));
        }
        let rel = t - t0;
        if !rel.is_finite() {
            return Err(SynthGraphError::InvalidParameter(
                "timestamp span overflows finite f64 range".to_owned(),
            ));
        }
        if rel > duration {
            return Err(SynthGraphError::InvalidParameter(format!(
                "timestamp span ({rel}) exceeds duration ({duration})"
            )));
        }
        prev_t = t;
    }
    // Events at a single instant carry no time scale to estimate.
    if sources.len() < 4 || prev_t <= t0 {
        return Ok((0.0, None));
    }

    // Compact active nodes only so `hawkes_log_likelihood` never scans empty nodes.
    let (times, window) = spread_rounded(timestamps, duration);
    let mut per_node: std::collections::BTreeMap<usize, Vec<f64>> =
        std::collections::BTreeMap::new();
    for (&u, &t) in sources.iter().zip(&times) {
        per_node.entry(u).or_default().push(t);
    }
    let mut active_series: Vec<Vec<f64>> = per_node.into_values().collect();
    for series in &mut active_series {
        series.sort_unstable_by(f64::total_cmp);
    }
    let fitted = maximise_hawkes(sources.len(), active_series.len(), |eta, decay| {
        hawkes_log_likelihood(&active_series, eta, decay)
    })?;
    in_caller_unit(fitted, window)
}

/// Estimate `(burstiness, hawkes_decay)` from an undirected event stream.
///
/// An undirected event `(x, y)` does not say which end started it. Each node
/// runs its own Hawkes process; an event's intensity is `own_x + own_y` (targets
/// drawn symmetrically), and the probability `own_x / (own_x + own_y)` that `x`
/// started it, filtered forward in time, weights the excitation each end gains.
/// A node's baseline rate is its share of its events: each event is split between
/// its two ends in proportion to their rates, iterated to the Poisson maximum
/// likelihood. The stationary start, the adjustment, the search and the BIC
/// selection are those of [`fit_hawkes_params_core`].
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] if lengths mismatch,
/// `duration <= 0`, a node id is out of range, an event is a self-loop, a
/// timestamp is not finite, or `duration` is so short that the decay overflows `f64`.
pub fn fit_hawkes_params_undirected_core(
    n_nodes: usize,
    edges: &[(usize, usize)],
    timestamps: &[f64],
    duration: f64,
) -> Result<(f64, Option<f64>), SynthGraphError> {
    check_size("n_nodes", n_nodes)?;
    if edges.len() != timestamps.len() {
        return Err(SynthGraphError::InvalidParameter(format!(
            "edges length ({}) does not match timestamps length ({})",
            edges.len(),
            timestamps.len()
        )));
    }
    if !duration.is_finite() || duration <= 0.0 {
        return Err(SynthGraphError::InvalidParameter(format!(
            "duration must be finite and > 0, got {duration}"
        )));
    }
    if edges.is_empty() {
        return Ok((0.0, None));
    }

    let t0 = timestamps[0];
    if !t0.is_finite() {
        return Err(SynthGraphError::InvalidParameter(format!(
            "non-finite timestamp {t0}"
        )));
    }
    let mut prev_t = t0;
    let mut active_map: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut active_incident: Vec<usize> = Vec::new();
    let mut events = Vec::with_capacity(edges.len());
    for (&(x, y), &t) in edges.iter().zip(timestamps.iter()) {
        if x >= n_nodes || y >= n_nodes {
            return Err(SynthGraphError::InvalidParameter(format!(
                "event ({x}, {y}) outside 0..{n_nodes}"
            )));
        }
        if x == y {
            return Err(SynthGraphError::InvalidParameter(format!(
                "event ({x}, {y}) is a self-loop"
            )));
        }
        if !t.is_finite() {
            return Err(SynthGraphError::InvalidParameter(format!(
                "non-finite timestamp {t}"
            )));
        }
        if t < prev_t {
            return Err(SynthGraphError::InvalidParameter(format!(
                "timestamps must be non-decreasing ({t} < {prev_t})"
            )));
        }
        let rel = t - t0;
        if !rel.is_finite() {
            return Err(SynthGraphError::InvalidParameter(
                "timestamp span overflows finite f64 range".to_owned(),
            ));
        }
        if rel > duration {
            return Err(SynthGraphError::InvalidParameter(format!(
                "timestamp span ({rel}) exceeds duration ({duration})"
            )));
        }
        prev_t = t;
        let lx = *active_map.entry(x).or_insert_with(|| {
            let id = active_incident.len();
            active_incident.push(0);
            id
        });
        let ly = *active_map.entry(y).or_insert_with(|| {
            let id = active_incident.len();
            active_incident.push(0);
            id
        });
        active_incident[lx] += 1;
        active_incident[ly] += 1;
        events.push((lx, ly, rel));
    }
    if edges.len() < 4 || prev_t <= t0 {
        return Ok((0.0, None));
    }

    let (times, window) = spread_rounded(timestamps, duration);
    for (event, t) in events.iter_mut().zip(times) {
        event.2 = t;
    }
    events.sort_unstable_by(|a, b| a.2.total_cmp(&b.2));
    let mut nodes = undirected_nodes(&events, &active_incident);
    let fitted = maximise_hawkes(edges.len(), nodes.len(), |eta, decay| {
        undirected_hawkes_log_likelihood(&events, &mut nodes, eta, decay)
    })?;
    in_caller_unit(fitted, window)
}

/// Event times in units of the window, and the window.
///
/// A fit would take rounded times for endlessly fast bursts. The events that share an instant then
/// move to random places in its step, where they may have been before the rounding, and the window
/// ends one step later. An event alone at its instant stays: its time may be exact.
fn spread_rounded(timestamps: &[f64], duration: f64) -> (Vec<f64>, f64) {
    let start = timestamps[0];
    // One instant reached by two calculations can differ by a few units in the last place.
    let noise = 4.0 * f64::EPSILON * start.abs().max(timestamps[timestamps.len() - 1].abs());
    let mut instants: Vec<(f64, usize)> = Vec::new();
    for &t in timestamps {
        match instants.last_mut() {
            Some((instant, events)) if t - *instant <= noise => {
                *instant = t;
                *events += 1;
            }
            _ => instants.push((t, 1)),
        }
    }
    let step = rounding_step(&instants, noise)
        .filter(|step| (duration + step).is_finite())
        .unwrap_or(0.0);
    let window = duration + step;
    let mut rng = seeded_rng(Some(0));
    let mut times = Vec::with_capacity(timestamps.len());
    for (t, events) in instants {
        for _ in 0..events {
            let moved = if events > 1 {
                step * rng.gen::<f64>()
            } else {
                0.0
            };
            times.push((t - start + moved) / window);
        }
    }
    (times, window)
}

/// The step of rounded times, which several events at one instant give away. `instants` are the
/// different times, with the number of events at each.
fn rounding_step(instants: &[(f64, usize)], noise: f64) -> Option<f64> {
    let coincidences: usize = instants.iter().map(|&(_, events)| events - 1).sum();
    if coincidences == 0 {
        return None;
    }
    let gaps = |fewest: usize| -> Vec<f64> {
        let shared = instants.iter().filter(|&&(_, events)| events >= fewest);
        let times: Vec<f64> = shared.map(|&(t, _)| t).collect();
        times.windows(2).map(|two| two[1] - two[0]).collect()
    };
    // Not the shortest gap: chance can make one tiny. A few coincidences mean a short step.
    let low = |gaps: &mut [f64]| {
        let rank = (gaps.len() / 10).min(coincidences);
        (!gaps.is_empty()).then(|| *gaps.select_nth_unstable_by(rank, f64::total_cmp).1)
    };
    // Dates among exact times: the instants that several events share are evenly spaced.
    let mut shared = gaps(2);
    if let Some(step) = low(&mut shared) {
        let same = |gap: &&f64| (*gap - step).abs() <= 2.0 * noise;
        let same = shared.iter().filter(same).count();
        if same > 1 && 4 * same >= shared.len() {
            return Some(step);
        }
    }
    low(&mut gaps(1))
}

/// Convert a fit on the window `[0, 1]` back to the time unit of `duration`.
fn in_caller_unit(
    (burstiness, decay): (f64, Option<f64>),
    duration: f64,
) -> Result<(f64, Option<f64>), SynthGraphError> {
    let decay = decay.map(|value| value / duration);
    if decay.is_some_and(f64::is_infinite) {
        return Err(SynthGraphError::InvalidParameter(format!(
            "duration ({duration:e}) is too short: hawkes_decay overflows f64; use a smaller time unit"
        )));
    }
    Ok((burstiness, decay))
}

/// An active node of an undirected stream.
#[derive(Clone, Default)]
struct UndirectedNode {
    /// Number of events it starts.
    rate: f64,
    /// Its part of the free rates: 1 in all for two nodes that only meet each other, since only
    /// the sum of their rates counts.
    free: f64,
    // The rest is scratch space of one likelihood evaluation.
    excitation: f64,
    last: f64,
    information: f64,
}

/// Node rates by Poisson maximum likelihood: every event is shared between its two ends in
/// proportion to their rates, until shares and rates agree.
fn undirected_nodes(events: &[(usize, usize, f64)], incident: &[usize]) -> Vec<UndirectedNode> {
    let mut own: Vec<f64> = incident
        .iter()
        .map(|&count| 0.5 * count_to_f64(count))
        .collect();
    for _ in 0..20 {
        let mut shares = vec![0.0_f64; own.len()];
        for &(x, y, _) in events {
            let by_x = own[x] / (own[x] + own[y]);
            shares[x] += by_x;
            shares[y] += 1.0 - by_x;
        }
        own = shares;
    }
    let mut nodes: Vec<UndirectedNode> = own
        .iter()
        .map(|&rate| UndirectedNode {
            rate,
            ..UndirectedNode::default()
        })
        .collect();
    for &(x, y, _) in events {
        let both = own[x] + own[y];
        nodes[x].free += own[x] / (both * both);
        nodes[y].free += own[y] / (both * both);
    }
    nodes
}

/// Log-likelihood of an undirected stream `(x, y, t)` over compacted active nodes.
/// Window, start and adjustment are those of [`hawkes_log_likelihood`].
fn undirected_hawkes_log_likelihood(
    events: &[(usize, usize, f64)],
    nodes: &mut [UndirectedNode],
    eta: f64,
    beta: f64,
) -> f64 {
    let one_minus_eta = 1.0 - eta;
    let alpha = eta * beta;
    for node in &mut *nodes {
        node.excitation = node.rate / beta;
        node.last = 0.0;
        node.information = 0.0;
    }
    let total = count_to_f64(events.len());
    let mut ll = 0.0_f64;
    let mut tail_sum = -(total / beta) * (-beta).exp_m1();
    for &(x, y, t) in events {
        let faded =
            |node: &UndirectedNode| node.excitation * (-beta * (t - node.last).max(0.0)).exp();
        let (ex, ey) = (faded(&nodes[x]), faded(&nodes[y]));
        let own_x = alpha.mul_add(ex, nodes[x].rate * one_minus_eta);
        let own_y = alpha.mul_add(ey, nodes[y].rate * one_minus_eta);
        let lam = own_x + own_y;
        if lam <= 0.0 || !lam.is_finite() {
            return f64::NEG_INFINITY;
        }
        ll += lam.ln();
        let started_by_x = own_x / lam;
        let weight = eta.mul_add((-beta * t).exp(), one_minus_eta);
        let information = rate_information(nodes[x].rate + nodes[y].rate, weight, lam);
        for (node, excitation) in [(x, ex + started_by_x), (y, ey + (1.0 - started_by_x))] {
            nodes[node].excitation = excitation;
            nodes[node].last = t;
            nodes[node].information += information;
        }
        tail_sum -= (-beta * (1.0 - t).max(0.0)).exp_m1();
    }
    let adjustment: f64 = nodes
        .iter()
        .map(|node| node.free * node.information.ln())
        .sum();
    ll - 0.5f64.mul_add(adjustment, total.mul_add(one_minus_eta, eta * tail_sum))
}

/// Grid search, local refinement and BIC selection against Poisson shared by
/// the directed and undirected Hawkes fits; `log_likelihood(eta, decay)`.
/// Times are in units of the window.
fn maximise_hawkes(
    n_events: usize,
    n_active: usize,
    mut log_likelihood: impl FnMut(f64, f64) -> f64,
) -> Result<(f64, Option<f64>), SynthGraphError> {
    let mean_rate = count_to_f64(n_events) / count_to_f64(n_active);
    let stop = stop::flag();
    let ll_poisson = log_likelihood(0.0, mean_rate);

    let eta_grid = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.92];
    let beta_mults = [
        0.001, 0.01, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 20.0, 40.0, 80.0, 160.0,
    ];

    let mut best_ll = ll_poisson;
    let mut best_eta = 0.0_f64;
    let mut best_decay = mean_rate * 10.0;

    for &eta in &eta_grid {
        for &mult in &beta_mults {
            check_stop(&stop)?;
            let decay = mean_rate * mult;
            let ll = log_likelihood(eta, decay);
            if ll > best_ll {
                best_ll = ll;
                best_eta = eta;
                best_decay = decay;
            }
        }
    }

    // Local refinement around the coarse maximum, with three sizes of step. The decay may lie
    // beyond the grid: while the best point is on the rim, the step keeps its size.
    if best_eta > 0.0 {
        let mut eta_step = 0.05_f64;
        let mut log_decay_step = 0.35_f64;
        let mut sizes = 3;
        for _ in 0..100 {
            let center_eta = best_eta;
            let center_ld = best_decay.ln();
            let mut on_rim = false;
            for de in [-2.0_f64, -1.0, 0.0, 1.0, 2.0] {
                let cand_eta = de.mul_add(eta_step, center_eta).clamp(0.01, 0.96);
                for db in [-2.0_f64, -1.0, 0.0, 1.0, 2.0] {
                    check_stop(&stop)?;
                    let cand_decay = db.mul_add(log_decay_step, center_ld).exp();
                    if !cand_decay.is_finite() || cand_decay <= 0.0 {
                        continue;
                    }
                    let ll = log_likelihood(cand_eta, cand_decay);
                    if ll > best_ll {
                        best_ll = ll;
                        best_eta = cand_eta;
                        best_decay = cand_decay;
                        on_rim = db.abs() > 1.5;
                    }
                }
            }
            if on_rim {
                continue;
            }
            eta_step *= 0.4;
            log_decay_step *= 0.4;
            sizes -= 1;
            if sizes == 0 {
                break;
            }
        }
    }

    // BIC threshold for 2 extra parameters (eta, decay) against homogeneous Poisson.
    let bic_penalty = (2.0 * count_to_f64(n_events).ln()).max(5.991);
    if 2.0 * (best_ll - ll_poisson) > bic_penalty && best_eta > 0.0 {
        Ok((best_eta, Some(best_decay)))
    } else {
        Ok((0.0, None))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unwrap keeps test assertions terse")]
mod tests {
    use super::*;

    #[test]
    fn coupled_signals_deterministic_and_zero_edges_evolves_independently() {
        let edges = [(0, 1), (1, 2), (0, 2)];
        let a =
            generate_coupled_signals_core(3, &edges, None, false, 10, 2, 0.2, 0.7, 0.1, Some(42))
                .unwrap();
        let b =
            generate_coupled_signals_core(3, &edges, None, false, 10, 2, 0.2, 0.7, 0.1, Some(42))
                .unwrap();
        assert_eq!(a, b);
        assert_eq!(a.signals_flat.len(), 3 * 10 * 2);

        let broken =
            generate_coupled_signals_core(3, &[], None, false, 10, 2, 0.2, 0.7, 0.1, Some(42))
                .unwrap();
        assert_eq!(broken.signals_flat.len(), 3 * 10 * 2);
        assert_ne!(a.signals_flat, broken.signals_flat);
    }

    #[test]
    fn undirected_hawkes_fit_recovers_burstiness() {
        // B4: doubling undirected events onto both ends and multiplying by 2 gave 0.95.
        let events =
            generate_temporal_events_core(200, 2, 300.0, 0.5, 0.8, 0.8, None, None, false, Some(5))
                .unwrap();
        let (burstiness, decay) =
            fit_hawkes_params_undirected_core(200, &events.edges, &events.timestamps, 300.0)
                .unwrap();
        assert!((burstiness - 0.8).abs() < 0.05, "burstiness {burstiness}");
        assert!(decay.is_some());

        let self_loop = fit_hawkes_params_undirected_core(3, &[(1, 1); 4], &[0.0; 4], 1.0);
        assert!(matches!(
            self_loop,
            Err(SynthGraphError::InvalidParameter(_))
        ));
    }

    #[test]
    fn temporal_events_are_sorted_homophilous_and_deterministic() {
        let e1 = generate_temporal_events_core(
            40,
            2,
            10.0,
            1.0,
            0.9,
            0.3,
            Some(2.5),
            Some(5.0),
            false,
            Some(7),
        )
        .unwrap();
        let e2 = generate_temporal_events_core(
            40,
            2,
            10.0,
            1.0,
            0.9,
            0.3,
            Some(2.5),
            Some(5.0),
            false,
            Some(7),
        )
        .unwrap();
        assert_eq!(e1, e2);
        assert_ne!(e1.edges, [] as [(usize, usize); 0]);
        assert!(e1.timestamps.windows(2).all(|w| w[0] <= w[1]));
        let intra = e1
            .edges
            .iter()
            .filter(|&&(u, v)| e1.node_labels[u] == e1.node_labels[v])
            .count();
        let ratio = count_to_f64(intra) / count_to_f64(e1.edges.len());
        assert!(ratio > 0.75, "expected high homophily, got {ratio}");
    }

    #[test]
    fn temporal_events_hawkes_fano_and_adn_heterogeneity() {
        // Exact Hawkes asymptotic Fano factor for eta = 0.5 is 1 / (1 - 0.5)^2 = 4.0,
        // with stationary per-node mean rate * duration = 50.0.
        let hawkes = generate_temporal_events_core(
            200,
            2,
            50.0,
            1.0,
            0.5,
            0.5,
            None,
            Some(10.0),
            true,
            Some(123),
        )
        .unwrap();
        let mut counts = vec![0usize; 200];
        for &(u, _) in &hawkes.edges {
            counts[u] += 1;
        }
        let mean = count_to_f64(counts.iter().sum()) / 200.0;
        let var = counts
            .iter()
            .map(|&c| {
                let d = count_to_f64(c) - mean;
                d * d
            })
            .sum::<f64>()
            / 199.0;
        let fano = var / mean;
        assert!(
            (45.0..=55.0).contains(&mean),
            "Hawkes stationary mean should stay near 50, got {mean}"
        );
        assert!(
            (2.8..=5.5).contains(&fano),
            "Hawkes Fano factor for eta=0.5 should be near 4.0, got {fano}"
        );

        // Perra ADN heterogeneity (gamma = 2.4) yields much higher variance in
        // per-node counts than uniform Poisson (None) while keeping the mean near 20.
        let uniform =
            generate_temporal_events_core(200, 2, 20.0, 1.0, 0.5, 0.0, None, None, true, Some(123))
                .unwrap();
        let adn = generate_temporal_events_core(
            200,
            2,
            20.0,
            1.0,
            0.5,
            0.0,
            Some(2.4),
            None,
            true,
            Some(123),
        )
        .unwrap();
        let count_var = |res: &TemporalEventsResult| {
            let mut c = vec![0usize; 200];
            for &(u, _) in &res.edges {
                c[u] += 1;
            }
            let m = count_to_f64(c.iter().sum()) / 200.0;
            let v = c
                .iter()
                .map(|&x| {
                    let d = count_to_f64(x) - m;
                    d * d
                })
                .sum::<f64>()
                / 199.0;
            (m, v)
        };
        let (m_uni, v_uni) = count_var(&uniform);
        let (m_adn, v_adn) = count_var(&adn);
        assert!(
            (18.0..=22.0).contains(&m_uni) && (18.0..=22.0).contains(&m_adn),
            "means should both stay near 20, got uniform={m_uni}, adn={m_adn}"
        );
        assert!(
            v_adn > 5.0 * v_uni,
            "ADN should be heavily overdispersed vs uniform Poisson: adn={v_adn}, uni={v_uni}"
        );

        // Extreme hawkes_decay near f64::MAX must fail loudly on intensity overflow
        // rather than silently truncating node timelines.
        let overflow_err = generate_temporal_events_core(
            20,
            2,
            100.0,
            2.0,
            0.5,
            0.9,
            None,
            Some(1e308),
            true,
            Some(42),
        );
        assert!(
            overflow_err.is_err(),
            "Hawkes intensity overflow must return an error instead of truncating silently"
        );
    }

    #[test]
    fn temporal_snapshots_persistence_one_freezes_graph_and_preserves_density() {
        let frozen =
            generate_temporal_snapshots_core(20, 2, 5, 0.4, 0.05, 1.0, 0.0, Some(9)).unwrap();
        let s0 = &frozen.edges[frozen.offsets[0]..frozen.offsets[1]];
        for t in 1..5 {
            let st = &frozen.edges[frozen.offsets[t]..frozen.offsets[t + 1]];
            assert_eq!(st, s0, "p_stay=1.0 must freeze snapshot edges");
        }

        let dyn_g =
            generate_temporal_snapshots_core(30, 2, 6, 0.3, 0.05, 0.7, 0.1, Some(11)).unwrap();
        assert_eq!(dyn_g.offsets.len(), 7);
        assert_eq!(dyn_g.labels_per_step.len(), 6 * 30);
        // Deterministic re-run.
        let dyn_g2 =
            generate_temporal_snapshots_core(30, 2, 6, 0.3, 0.05, 0.7, 0.1, Some(11)).unwrap();
        assert_eq!(dyn_g, dyn_g2);
    }

    #[test]
    fn a_vanishing_pair_probability_draws_no_edge() {
        // `1 - p` rounds to 1 below 2⁻⁵⁴: every skip used to be 0 and every pair an edge.
        let block_a: Vec<usize> = (0..50).collect();
        let block_b: Vec<usize> = (50..100).collect();
        let mut rng = seeded_rng(Some(1));
        let mut edge_set = HashSet::new();
        sample_intra_block(&block_a, 1e-17, &mut rng, &mut edge_set);
        sample_inter_block(&block_a, &block_b, 1e-17, &mut rng, &mut edge_set);
        assert!(edge_set.is_empty());
    }

    #[test]
    fn coupled_signals_handles_extreme_weights_without_nan() {
        let edges = [(0, 1), (1, 2), (0, 2)];
        for w in [1e308_f64, 1e-320_f64] {
            let weights = [w, w, w];
            let res = generate_coupled_signals_core(
                3,
                &edges,
                Some(&weights),
                false,
                8,
                2,
                0.3,
                0.7,
                0.1,
                Some(5),
            )
            .unwrap();
            assert!(
                res.signals_flat.iter().all(|v| v.is_finite()),
                "extreme weight {w} produced non-finite signals"
            );
        }
    }

    #[test]
    fn hawkes_fit_validates_inputs_even_below_four_events_and_rejects_span_overflow() {
        // Invalid inputs with < 4 events must still error rather than returning (0.0, None).
        assert!(fit_hawkes_params_core(3, &[5], &[0.0], 1.0).is_err());
        assert!(fit_hawkes_params_core(3, &[0, 1], &[1.0, 0.5], 1.0).is_err());
        assert!(fit_hawkes_params_core(3, &[0, 1], &[0.0, 5.0], 1.0).is_err());
        assert!(fit_hawkes_params_undirected_core(3, &[(1, 1)], &[0.0], 1.0).is_err());
        assert!(fit_hawkes_params_undirected_core(3, &[(0, 1), (1, 2)], &[0.0, 5.0], 1.0).is_err());
    }

    #[test]
    fn hawkes_streams_are_stationary_from_time_zero() {
        // An empty start gave 36% of the rate in the first quarter and 45% of the variance.
        let events = generate_temporal_events_core(
            4000,
            2,
            20.0,
            1.5,
            0.5,
            0.8,
            None,
            Some(0.5),
            true,
            Some(1),
        )
        .unwrap();
        let mut quarters = [0_usize; 4];
        let mut counts = vec![0_usize; 4000];
        for (&(u, _), &t) in events.edges.iter().zip(&events.timestamps) {
            quarters[[5.0, 10.0, 15.0].iter().filter(|&&end| t >= end).count()] += 1;
            counts[u] += 1;
        }
        for quarter in quarters {
            let ratio = count_to_f64(quarter) / (4000.0 * 1.5 * 5.0);
            assert!(
                (ratio - 1.0).abs() < 0.05,
                "events per quarter {quarters:?}"
            );
        }
        let squares = counts
            .iter()
            .map(|&count| (count_to_f64(count) - 30.0).powi(2));
        // Stationary variance: 30 · (1 + 24 · (1 - (1 - e⁻²) / 2)).
        let ratio = squares.sum::<f64>() / 4000.0 / 438.72;
        assert!((ratio - 1.0).abs() < 0.15, "count variance ratio {ratio}");
    }

    #[test]
    fn extreme_decays_keep_the_requested_rate() {
        let count = |rate: f64, decay: f64| {
            generate_temporal_events_core(
                200,
                2,
                20.0,
                rate,
                0.5,
                0.5,
                None,
                Some(decay),
                true,
                Some(1),
            )
            .unwrap()
            .edges
            .len()
        };
        assert!((3700..=4300).contains(&count(1.0, 1e-300)));
        assert_eq!(count(1e-30, 1e300), 0);
        // The scale of the stationary start overflows, but no intensity does.
        let overflow = generate_temporal_events_core(
            2,
            1,
            1.0,
            1.0,
            0.5,
            0.99,
            None,
            Some(5e306),
            true,
            Some(1),
        );
        assert!(overflow.is_ok());
    }

    /// Fit of a stream whose times are multiplied by `scale`, the decay in the original unit.
    fn refit(events: &TemporalEventsResult, n_nodes: usize, scale: f64) -> (f64, Option<f64>) {
        let ts: Vec<f64> = events.timestamps.iter().map(|t| t * scale).collect();
        let span = ts[ts.len() - 1] - ts[0];
        let (burstiness, decay) = if events.directed {
            let sources: Vec<usize> = events.edges.iter().map(|&(u, _)| u).collect();
            fit_hawkes_params_core(n_nodes, &sources, &ts, span)
        } else {
            fit_hawkes_params_undirected_core(n_nodes, &events.edges, &ts, span)
        }
        .unwrap();
        (burstiness, decay.map(|value| value * scale))
    }

    #[test]
    fn hawkes_fits_hold_on_short_windows() {
        let fit = |duration, rate, burstiness, activity_exponent, decay, directed| {
            let events = generate_temporal_events_core(
                400,
                2,
                duration,
                rate,
                0.5,
                burstiness,
                activity_exponent,
                Some(decay),
                directed,
                Some(1),
            )
            .unwrap();
            refit(&events, 400, 1.0).0
        };
        for directed in [true, false] {
            // Node rates estimated from the same 30 events per node hid the bursts: 0.37 to 0.40.
            for activity_exponent in [None, Some(2.5)] {
                let burstiness = fit(30.0, 1.0, 0.5, activity_exponent, 1.0, directed);
                assert!(
                    (burstiness - 0.5).abs() < 0.05,
                    "{burstiness} with {activity_exponent:?}, directed {directed}"
                );
            }
            // Two relaxation times are too short for the whole 0.8, but gave only 0.48 to 0.54.
            let burstiness = fit(20.0, 1.5, 0.8, None, 0.5, directed);
            assert!(burstiness > 0.55, "{burstiness}, directed {directed}");
        }
    }

    #[test]
    fn a_raised_stop_flag_ends_the_hawkes_search() {
        // Raised at the first evaluation, or once the grid (1 + 140 of them) is done.
        for raised_at in [1, 142] {
            let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            stop::set(std::sync::Arc::clone(&flag));
            let mut calls = 0;
            let stopped = maximise_hawkes(100, 1, |eta, _| {
                calls += 1;
                flag.store(calls >= raised_at, std::sync::atomic::Ordering::Relaxed);
                eta
            });
            stop::set(std::sync::Arc::default());
            assert!(matches!(stopped, Err(SynthGraphError::GenerationFailed(_))));
            assert_eq!(calls, raised_at);
        }
    }

    #[test]
    fn hawkes_fits_hold_with_few_events_per_node() {
        for directed in [true, false] {
            // Three events per node, over fifty relaxation times.
            let events = generate_temporal_events_core(
                400,
                2,
                250.0,
                0.012,
                0.5,
                0.8,
                None,
                Some(1.0),
                directed,
                Some(1),
            )
            .unwrap();
            let burstiness = refit(&events, 400, 1.0).0;
            assert!(
                (burstiness - 0.8).abs() < 0.05,
                "{burstiness}, directed {directed}"
            );
        }
    }

    /// Stream with one event per node and unit of time, refitted once its times are rounded.
    fn refit_rounded(
        (n_nodes, duration): (usize, f64),
        burstiness: f64,
        decay: f64,
        round: impl Fn(f64) -> f64,
        directed: bool,
    ) -> (f64, Option<f64>) {
        let mut events = generate_temporal_events_core(
            n_nodes,
            1,
            duration,
            1.0,
            1.0,
            burstiness,
            None,
            Some(decay),
            directed,
            Some(1),
        )
        .unwrap();
        for t in &mut events.timestamps {
            *t = round(*t);
        }
        events.timestamps.sort_by(f64::total_cmp);
        refit(&events, n_nodes, 1.0)
    }

    #[test]
    fn hawkes_fits_find_decays_far_from_the_event_rate() {
        // The search used to stop at 0.03 and 480 times the event rate.
        for (stream, burstiness, decay) in [((200, 100.0), 0.5, 3000.0), ((10, 5000.0), 0.8, 0.02)]
        {
            for directed in [true, false] {
                let (fitted, found) = refit_rounded(stream, burstiness, decay, |t| t, directed);
                let ratio = found.unwrap() / decay;
                assert!(
                    (fitted - burstiness).abs() < 0.05 && (0.75..1.35).contains(&ratio),
                    "{burstiness} -> {fitted}, decay {decay} x {ratio}, directed {directed}"
                );
            }
        }
        // Bursts of a thousand events: no value of the grid above 0.1 beats a steady stream.
        let (fitted, found) = refit_rounded((3, 60_000.0), 0.5, 0.001, |t| t, true);
        assert!((0.4..0.6).contains(&fitted), "{fitted}, decay {found:?}");
    }

    #[test]
    fn hawkes_fits_hold_on_rounded_times() {
        // Events at one instant looked like endless bursts: 0.08 to 0.7 for any stream.
        let step = |size: f64| move |t: f64| (t / size).floor() * size;
        // Half of the instants reached by another calculation, one unit in the last place away.
        let uneven = |t: f64| {
            let instant = (t / 0.1).floor() * 0.1;
            if t.to_bits().is_multiple_of(2) {
                instant
            } else {
                f64::from_bits(instant.to_bits() + 1)
            }
        };
        // Whole times for a third of the events only.
        let some = |t: f64| {
            if t.to_bits().is_multiple_of(3) {
                t.floor()
            } else {
                t
            }
        };
        for directed in [true, false] {
            for burstiness in [0.0, 0.5] {
                let fits = [
                    refit_rounded((200, 100.0), burstiness, 1.0, step(0.1), directed),
                    refit_rounded((200, 100.0), burstiness, 1.0, step(1.0), directed),
                    refit_rounded((200, 100.0), burstiness, 1.0, step(3.0), directed),
                    refit_rounded((200, 100.0), burstiness, 30.0, step(0.1), directed),
                    refit_rounded((200, 100.0), burstiness, 1.0, uneven, directed),
                    refit_rounded((200, 100.0), burstiness, 1.0, some, directed),
                ];
                assert!(
                    fits.iter().all(|fit| (fit.0 - burstiness).abs() < 0.06),
                    "{burstiness} -> {fits:?}, directed {directed}"
                );
            }
        }
    }

    #[test]
    fn undirected_fit_finds_no_bursts_in_a_static_network() {
        // Uniform times on a 10 x 190 bipartite network were fitted with burstiness 0.9.
        let mut rng = seeded_rng(Some(1));
        let mut edges: Vec<(usize, usize)> = Vec::new();
        let mut times: Vec<f64> = Vec::new();
        for _ in 0..3000 {
            edges.push((rng.gen_range(0..10), rng.gen_range(10..200)));
            times.push(rng.gen::<f64>() * 100.0);
        }
        times.sort_by(f64::total_cmp);
        let span = times[2999] - times[0];
        let (_, decay) = fit_hawkes_params_undirected_core(200, &edges, &times, span).unwrap();
        assert!(decay.is_none());
    }

    #[test]
    fn hawkes_fits_depend_neither_on_the_time_unit_nor_on_silent_nodes() {
        // Nanoseconds instead of seconds moved the burstiness from 0.61 to 0.95, and 99 900 more
        // nodes without any event to 0.86.
        for directed in [true, false] {
            let events = generate_temporal_events_core(
                100,
                2,
                50.0,
                1.0,
                0.8,
                0.6,
                None,
                None,
                directed,
                Some(0),
            )
            .unwrap();
            let reference = refit(&events, 100, 1.0);
            assert!((reference.0 - 0.6).abs() < 0.05 && reference.1.is_some());
            // A power of two rescales every time exactly; 2^1018 brings the span near `f64::MAX`.
            for exponent in [-900, -30, 30, 1018] {
                assert_eq!(
                    refit(&events, 100, 2.0_f64.powi(exponent)),
                    reference,
                    "2^{exponent}"
                );
            }
            assert_eq!(refit(&events, 100_000, 1.0), reference, "silent nodes");
        }
    }

    #[test]
    fn hawkes_fits_survive_degenerate_spans() {
        let fits = |times: &[f64], duration: f64| {
            let edges = vec![(0, 1); times.len()];
            let sources = vec![0; times.len()];
            [
                fit_hawkes_params_core(200, &sources, times, duration),
                fit_hawkes_params_undirected_core(200, &edges, times, duration),
            ]
        };
        // Events at one instant carry no time scale; they were fitted with burstiness 0.96.
        for fit in fits(&[5.0; 30], 1.0) {
            assert_eq!(fit.unwrap(), (0.0, None));
        }
        // A burst in a span so short that its decay is above `f64::MAX`.
        let mut times: Vec<f64> = (0..30).map(|i| f64::from(i) * 1e-311).collect();
        times.push(1e-307);
        for fit in fits(&times, 1e-307) {
            assert!(matches!(fit, Err(SynthGraphError::InvalidParameter(_))));
        }
        // Rounded times in a window that has no room for one more step below `f64::MAX`.
        times = [[0.0; 15], [1.7e308; 15]].concat();
        for fit in fits(&times, 1.7e308) {
            assert!(fit.unwrap().1.is_none_or(|decay| decay > 0.0));
        }
    }

    #[test]
    fn rounded_times_move_within_their_step() {
        let (times, window) = spread_rounded(&[10.0, 10.0, 12.0, 14.0, 14.0], 4.0);
        let steps: Vec<f64> = times.iter().map(|t| (t * window / 2.0).floor()).collect();
        assert_eq!((steps, window), (vec![0.0, 0.0, 1.0, 2.0, 2.0], 6.0));
        assert!(times[2].mul_add(window, -2.0).abs() < 1e-12, "{times:?}");
        // Without two events at one instant, nothing says that the times are rounded.
        let spread = spread_rounded(&[10.0, 12.0, 14.0], 4.0);
        assert_eq!(spread, (vec![0.0, 0.5, 1.0], 4.0));
    }

    #[test]
    fn the_step_of_rounded_times_is_found() {
        let rng = &mut seeded_rng(Some(1));
        let twice = |days: i32| (0..2 * days).map(|i| f64::from(i / 2));
        let squares = (0..40).map(|i| f64::from(i * i));
        for (step, mut times) in [
            // Two events on each day, and two more on a time off this grid.
            (1.0, Vec::from_iter(twice(20).chain([5.001; 2]))),
            // Few days, or few events with only a day, among exact times.
            (1.0, Vec::from_iter(twice(5).chain([2.4]))),
            (
                1.0,
                Vec::from_iter(twice(20).chain((1..200).map(|i| 0.093 * f64::from(i)))),
            ),
            // Most of these days have no event, and very few have two.
            (
                1.0,
                Vec::from_iter((0..300).map(|_| f64::from(rng.gen_range(0..3000)))),
            ),
            // The gaps are 1, 3, 5...: one coincidence takes the second one, two the third one.
            (3.0, Vec::from_iter(squares.clone().chain([4.0]))),
            (5.0, Vec::from_iter(squares.chain([4.0, 900.0]))),
        ] {
            times.sort_by(f64::total_cmp);
            let duration = times[times.len() - 1] - times[0];
            let found = spread_rounded(&times, duration).1 - duration;
            assert!((found - step).abs() < 1e-9, "{found} for {step}: {times:?}");
        }
    }

    #[test]
    fn explicit_equal_sizes_match_the_balanced_generators() {
        assert_eq!(
            generate_temporal_snapshots_with_sizes(&[4, 3, 3], 5, 0.5, 0.1, 0.7, 0.2, Some(3))
                .unwrap(),
            generate_temporal_snapshots_core(10, 3, 5, 0.5, 0.1, 0.7, 0.2, Some(3)).unwrap()
        );
        let events = |sizes: &[usize], burstiness: f64| {
            generate_temporal_events_with_sizes(
                sizes,
                20.0,
                1.0,
                0.8,
                burstiness,
                None,
                None,
                false,
                Some(3),
            )
        };
        for burstiness in [0.0, 0.3] {
            assert_eq!(
                events(&[4, 3, 3], burstiness).unwrap(),
                generate_temporal_events_core(
                    10,
                    3,
                    20.0,
                    1.0,
                    0.8,
                    burstiness,
                    None,
                    None,
                    false,
                    Some(3),
                )
                .unwrap()
            );
        }
        for bad in [&[][..], &[3, 0], &[usize::MAX, 1]] {
            assert!(events(bad, 0.0).is_err());
            assert!(
                generate_temporal_snapshots_with_sizes(bad, 5, 0.5, 0.1, 0.7, 0.2, Some(3))
                    .is_err()
            );
        }
    }

    #[test]
    fn unequal_groups_keep_their_sizes_under_drift() {
        let labels = |label_switch_prob: f64| {
            generate_temporal_snapshots_with_sizes(
                &[400, 150, 50],
                200,
                0.0,
                0.0,
                0.5,
                label_switch_prob,
                Some(1),
            )
            .map(|snapshots| snapshots.labels_per_step)
        };
        // Joining a group whatever its size would even them out at 200 nodes each.
        let drifting = labels(0.05).unwrap();
        for (group, size) in [(0, 400.0), (1, 150.0), (2, 50.0)] {
            let members = drifting.iter().filter(|&&label| label == group).count();
            let mean = count_to_f64(members) / 200.0;
            assert!((mean - size).abs() < 10.0, "group {group}: {mean} nodes");
        }
        let switches = drifting
            .iter()
            .zip(&drifting[600..])
            .filter(|(before, after)| before != after)
            .count();
        let rate = count_to_f64(switches) / (199.0 * 600.0);
        assert!((rate - 0.05).abs() < 0.003, "switch rate {rate}");
        // The nodes of the smallest group cannot leave more often than always.
        assert!(labels(0.53).is_ok());
        assert!(labels(0.54).is_err());
    }

    #[test]
    fn events_leaving_a_middle_group_reach_every_other_node() {
        let events =
            generate_temporal_events_core(9, 3, 20.0, 5.0, 0.0, 0.0, None, None, true, Some(1))
                .unwrap();
        assert!(events.edges.iter().all(|&(u, v)| u / 3 != v / 3));
        let targets: HashSet<usize> = events
            .edges
            .iter()
            .filter(|edge| edge.0 == 4)
            .map(|edge| edge.1)
            .collect();
        assert_eq!(targets, HashSet::from([0, 1, 2, 6, 7, 8]));
    }
}
