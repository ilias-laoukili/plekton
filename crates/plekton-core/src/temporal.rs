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
//!    and exact univariate exponential-kernel Hawkes self-excitation (Hawkes,
//!    *Biometrika* 58(1), 83–90, 1971, doi:10.1093/biomet/58.1.83) simulated via
//!    Ogata's modified thinning algorithm (Ogata, *IEEE Trans. Inf. Theory*
//!    27(1), 23–31, 1981, doi:10.1109/TIT.1981.1056305), with persistent unique
//!    `event_ids`.
//! 3. **Discrete-time dynamic snapshots** ([`generate_temporal_snapshots_core`]):
//!    Markovian edge formation–dissolution dynamic SBM with exact stationary
//!    density `(p_in, p_out)`, edge persistence `p_stay`, and optional community drift.

use std::collections::HashSet;

use plekton_metrics::count_to_f64;
use rand::Rng;
use rand_distr::{Distribution, Exp1, StandardNormal};

use crate::{
    sampling::{check_size, decode_upper_tri, seeded_rng},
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

/// Assign `n_nodes` evenly to `n_communities` contiguous blocks (same rule as `sbm`).
fn balanced_blocks(n_nodes: usize, n_communities: usize) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut labels = vec![0usize; n_nodes];
    let mut blocks = vec![Vec::new(); n_communities];
    let base = n_nodes / n_communities;
    let rem = n_nodes % n_communities;
    let mut node = 0usize;
    for (c, block) in blocks.iter_mut().enumerate() {
        let size = base + usize::from(c < rem);
        for _ in 0..size {
            labels[node] = c;
            block.push(node);
            node += 1;
        }
    }
    (labels, blocks)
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
/// - **Exact univariate exponential-kernel Hawkes process** (Hawkes,
///   *Biometrika* 58(1), 83–90, 1971, `doi:10.1093/biomet/58.1.83`), simulated
///   on `[0, duration)` from empty initial history via Ogata's modified thinning
///   algorithm (Ogata, *IEEE Trans. Inf. Theory* 27(1), 23–31, 1981,
///   `doi:10.1109/TIT.1981.1056305`) in `O(1)` per candidate step:
///   `λ_u(t) = μ_u + Σ_{t_i < t} α · exp(-β (t - t_i))` with branching ratio
///   `η = burstiness ∈ [0, 1)`, baseline `μ_u = a_u · (1 - η)`, excitation jump
///   `α = η · β`, and decay rate `β = hawkes_decay.unwrap_or(10.0 * rate)`.
///   At `burstiness == 0.0`, this reduces to an exact homogeneous Poisson
///   process with rate `a_u`; for `η > 0`, the stationary asymptotic rate is
///   `a_u` and the asymptotic count Fano factor is `1 / (1 - η)²`.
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
    check_size("n_nodes", n_nodes)?;
    validate_event_inputs(
        n_nodes,
        n_communities,
        duration,
        rate,
        homophily,
        burstiness,
        activity_exponent,
        hawkes_decay,
    )?;

    let (node_labels, blocks) = balanced_blocks(n_nodes, n_communities);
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
    let mut excitation = 0.0_f64;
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

#[allow(
    clippy::too_many_arguments,
    reason = "validates all event-generator inputs together"
)]
fn validate_event_inputs(
    n_nodes: usize,
    n_communities: usize,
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
    if n_communities == 0 || n_communities > n_nodes {
        return Err(SynthGraphError::InvalidParameter(format!(
            "n_communities must be in 1..={n_nodes}, got {n_communities}"
        )));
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
        let other_count = n_nodes - same_block.len();
        let mut target_offset = rng.gen_range(0..other_count);
        for (c, blk) in blocks.iter().enumerate() {
            if c == comm_u {
                continue;
            }
            if target_offset < blk.len() {
                return blk[target_offset];
            }
            target_offset -= blk.len();
        }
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
/// the stationary densities `p_in`, `p_out` on balanced blocks).
fn validate_snapshot_request(
    n_nodes: usize,
    n_communities: usize,
    n_steps: usize,
    p_in: f64,
    p_out: f64,
    p_stay: f64,
    label_switch_prob: f64,
) -> Result<(), SynthGraphError> {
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
    check_size("n_nodes", n_nodes)?;
    if n_steps > MAX_SNAPSHOTS {
        return Err(SynthGraphError::InvalidParameter(format!(
            "n_steps ({n_steps}) exceeds MAX_SNAPSHOTS ({MAX_SNAPSHOTS})"
        )));
    }
    check_size("n_nodes * n_steps", n_nodes.saturating_mul(n_steps))?;
    let pairs = |size: usize| count_to_f64(size) * count_to_f64(size.saturating_sub(1)) / 2.0;
    let base = n_nodes / n_communities;
    let rem = n_nodes % n_communities;
    let intra = count_to_f64(rem).mul_add(
        pairs(base + 1),
        count_to_f64(n_communities - rem) * pairs(base),
    );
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
    validate_snapshot_request(
        n_nodes,
        n_communities,
        n_steps,
        p_in,
        p_out,
        p_stay,
        label_switch_prob,
    )?;

    let mut rng = seeded_rng(seed);
    let (mut labels, mut blocks) = balanced_blocks(n_nodes, n_communities);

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
            let mut changed = false;
            for lbl in &mut labels {
                if rng.gen::<f64>() < label_switch_prob {
                    let raw = rng.gen_range(0..(n_communities - 1));
                    *lbl = if raw >= *lbl { raw + 1 } else { raw };
                    changed = true;
                }
            }
            if changed {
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

/// Exact `O(M)` exponential-kernel Hawkes log-likelihood via Ogata's recursion.
fn hawkes_log_likelihood(per_node: &[Vec<f64>], duration: f64, eta: f64, beta: f64) -> f64 {
    let mut ll = 0.0_f64;
    let one_minus_eta = 1.0 - eta;
    let alpha = eta * beta;
    for ts in per_node {
        if ts.is_empty() {
            continue;
        }
        let a_u = count_to_f64(ts.len()) / duration;
        let mu_u = a_u * one_minus_eta;
        let mut a_rec = 0.0_f64;
        let mut prev_t = ts[0];
        let mut tail_sum = 0.0_f64;
        for (k, &t) in ts.iter().enumerate() {
            if k > 0 {
                let dt = (t - prev_t).max(0.0);
                a_rec = (-beta * dt).exp() * (1.0 + a_rec);
                prev_t = t;
            }
            let lam = alpha.mul_add(a_rec, mu_u);
            if lam <= 0.0 || !lam.is_finite() {
                return f64::NEG_INFINITY;
            }
            ll += lam.ln();
            let rem = (duration - t).max(0.0);
            tail_sum += -(-beta * rem).exp_m1();
        }
        ll -= mu_u.mul_add(duration, eta * tail_sum);
    }
    ll
}

/// Estimate univariate exponential-kernel Hawkes parameters `(burstiness, hawkes_decay)`
/// from a sorted event stream in `O(M)` per likelihood evaluation.
///
/// Uses exact Ogata log-likelihood maximisation with BIC model selection against
/// a homogeneous Poisson process (`burstiness = 0.0`, `hawkes_decay = None`).
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] if lengths mismatch, `duration <= 0`,
/// or a node id is out of range.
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
    let mut per_node: std::collections::HashMap<usize, Vec<f64>> = std::collections::HashMap::new();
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
        per_node.entry(u).or_default().push(rel);
    }
    if sources.len() < 4 || n_nodes == 0 {
        return Ok((0.0, None));
    }

    // Compact active nodes only so `hawkes_log_likelihood` never scans empty nodes.
    let mut active_nodes: Vec<(usize, Vec<f64>)> = per_node.into_iter().collect();
    active_nodes.sort_unstable_by_key(|&(u, _)| u);
    let active_series: Vec<Vec<f64>> = active_nodes.into_iter().map(|(_, ts)| ts).collect();
    let mean_rate = (count_to_f64(sources.len()) / (count_to_f64(n_nodes) * duration)).max(1e-6);
    Ok(maximise_hawkes(sources.len(), mean_rate, |eta, decay| {
        hawkes_log_likelihood(&active_series, duration, eta, decay)
    }))
}

/// Estimate `(burstiness, hawkes_decay)` from an undirected event stream.
///
/// An undirected event `(x, y)` does not say which end started it. Each node
/// runs its own Hawkes process; an event's intensity is `own_x + own_y` (targets
/// drawn symmetrically), and the probability `own_x / (own_x + own_y)` that `x`
/// started it, filtered forward in time, weights the excitation each end gains.
/// A node's baseline rate is its incident rate minus the mean rate `M / (N T)`
/// at which it receives events (floored at 1% of that rate). The search and the
/// BIC selection are those of [`fit_hawkes_params_core`].
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] if lengths mismatch,
/// `duration <= 0`, a node id is out of range, an event is a self-loop, or a
/// timestamp is not finite.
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
    if edges.len() < 4 || n_nodes == 0 {
        return Ok((0.0, None));
    }

    let mean_rate = (count_to_f64(edges.len()) / (count_to_f64(n_nodes) * duration)).max(1e-6);
    let inactive_rate = 0.01 * mean_rate;
    let active_rates: Vec<f64> = active_incident
        .iter()
        .map(|&count| (count_to_f64(count) / duration - mean_rate).max(inactive_rate))
        .collect();
    let n_inactive = n_nodes.saturating_sub(active_rates.len());
    let total_own_rate: f64 =
        count_to_f64(n_inactive).mul_add(inactive_rate, active_rates.iter().sum::<f64>());
    let mut excitation = vec![0.0_f64; active_rates.len()];
    let mut last = vec![0.0_f64; active_rates.len()];
    Ok(maximise_hawkes(edges.len(), mean_rate, |eta, decay| {
        undirected_hawkes_log_likelihood(
            &events,
            &active_rates,
            total_own_rate,
            duration,
            eta,
            decay,
            &mut excitation,
            &mut last,
        )
    }))
}

/// Log-likelihood of an undirected stream `(x, y, t)` over compacted active nodes
/// with reused scratch buffers (zero allocations per likelihood evaluation).
#[allow(
    clippy::too_many_arguments,
    reason = "internal Hawkes likelihood evaluator with reused scratch buffers"
)]
fn undirected_hawkes_log_likelihood(
    events: &[(usize, usize, f64)],
    own_rates: &[f64],
    total_own_rate: f64,
    duration: f64,
    eta: f64,
    beta: f64,
    excitation: &mut [f64],
    last: &mut [f64],
) -> f64 {
    let one_minus_eta = 1.0 - eta;
    let alpha = eta * beta;
    excitation.fill(0.0);
    last.fill(0.0);
    let mut ll = 0.0_f64;
    let mut tail_sum = 0.0_f64;
    for &(x, y, t) in events {
        let ex = excitation[x] * (-beta * (t - last[x]).max(0.0)).exp();
        let ey = excitation[y] * (-beta * (t - last[y]).max(0.0)).exp();
        let own_x = alpha.mul_add(ex, own_rates[x] * one_minus_eta);
        let own_y = alpha.mul_add(ey, own_rates[y] * one_minus_eta);
        let lam = own_x + own_y;
        if lam <= 0.0 || !lam.is_finite() {
            return f64::NEG_INFINITY;
        }
        ll += lam.ln();
        let started_by_x = own_x / lam;
        excitation[x] = ex + started_by_x;
        excitation[y] = ey + (1.0 - started_by_x);
        last[x] = t;
        last[y] = t;
        tail_sum -= (-beta * (duration - t).max(0.0)).exp_m1();
    }
    let baseline = total_own_rate * one_minus_eta;
    ll - baseline.mul_add(duration, eta * tail_sum)
}

/// Grid search, local refinement and BIC selection against Poisson shared by
/// the directed and undirected Hawkes fits; `log_likelihood(eta, decay)`.
fn maximise_hawkes(
    n_events: usize,
    mean_rate: f64,
    mut log_likelihood: impl FnMut(f64, f64) -> f64,
) -> (f64, Option<f64>) {
    let ll_poisson = log_likelihood(0.0, mean_rate);

    let eta_grid = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.92];
    let beta_mults = [
        0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 20.0, 40.0, 80.0, 160.0,
    ];

    let mut best_ll = ll_poisson;
    let mut best_eta = 0.0_f64;
    let mut best_decay = mean_rate * 10.0;

    for &eta in &eta_grid {
        for &mult in &beta_mults {
            let decay = mean_rate * mult;
            let ll = log_likelihood(eta, decay);
            if ll > best_ll {
                best_ll = ll;
                best_eta = eta;
                best_decay = decay;
            }
        }
    }

    // Three rounds of local refinement around the coarse maximum.
    if best_eta > 0.0 {
        let mut eta_step = 0.05_f64;
        let mut log_decay_step = 0.35_f64;
        for _ in 0..3 {
            let center_eta = best_eta;
            let center_ld = best_decay.ln();
            for de in [-2.0_f64, -1.0, 0.0, 1.0, 2.0] {
                let cand_eta = de.mul_add(eta_step, center_eta).clamp(0.01, 0.96);
                for db in [-2.0_f64, -1.0, 0.0, 1.0, 2.0] {
                    let cand_decay = db.mul_add(log_decay_step, center_ld).exp();
                    if !cand_decay.is_finite() || cand_decay <= 0.0 {
                        continue;
                    }
                    let ll = log_likelihood(cand_eta, cand_decay);
                    if ll > best_ll {
                        best_ll = ll;
                        best_eta = cand_eta;
                        best_decay = cand_decay;
                    }
                }
            }
            eta_step *= 0.4;
            log_decay_step *= 0.4;
        }
    }

    // BIC threshold for 2 extra parameters (eta, decay) against homogeneous Poisson.
    let bic_penalty = (2.0 * count_to_f64(n_events).ln()).max(5.991);
    if 2.0 * (best_ll - ll_poisson) > bic_penalty && best_eta > 0.0 {
        (best_eta, Some(best_decay))
    } else {
        (0.0, None)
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
}
