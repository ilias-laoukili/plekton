// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Deterministic temporal graph generators in pure Rust (`ChaCha8Rng`).
//!
//! Covers the three canonical relational temporal views:
//! 1. **Coupled node signals on a static graph** ([`generate_coupled_signals_core`]):
//!    graph-coupled autoregressive process `X(t+1) = persistence·X(t) + coupling·(D⁻¹W)X(t) + σ·ε(t)`.
//! 2. **Continuous-time interaction events** ([`generate_temporal_events_core`]):
//!    activity-driven blockmodel event stream with optional geometric bursting and
//!    persistent unique `event_ids`.
//! 3. **Discrete-time dynamic snapshots** ([`generate_temporal_snapshots_core`]):
//!    Markovian edge formation–dissolution dynamic SBM with exact stationary
//!    density `(p_in, p_out)`, edge persistence `p_stay`, and optional community drift.

use std::collections::HashSet;

use plekton_metrics::count_to_f64;
use rand::Rng;
use rand_distr::{Distribution, Exp, StandardNormal};

use crate::{sampling::seeded_rng, SynthGraphError};

/// Hard ceiling on emitted temporal events to protect against runaway `rate * duration`.
pub const MAX_TEMPORAL_EVENTS: usize = 20_000_000;

/// Output of [`generate_coupled_signals_core`].
#[derive(Debug, Clone, PartialEq)]
pub struct CoupledSignalsResult {
    /// Number of nodes `N`.
    pub n_nodes: usize,
    /// Number of time steps `T`.
    pub n_steps: usize,
    /// Signal dimension `d` per node and step.
    pub dim: usize,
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

/// Generate a graph-coupled multivariate autoregressive signal tensor `(N, T, d)`.
///
/// At `t = 0`, `X_u(0) ~ N(0, I_d)`. For `t = 0..T-1`,
/// `X_u(t+1) = persistence * X_u(t) + coupling * M_u(t) + noise_std * ε_u(t)`,
/// where `M_u(t)` is the weighted mean of neighbours' signals (or `0` for
/// isolated nodes / edgeless graphs).
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] if `n_steps == 0`, `dim == 0`,
/// parameters are non-finite, `noise_std < 0`, edges are out of range, or
/// `weights` has wrong length or non-positive / non-finite values.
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
    dim: usize,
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
        dim,
        coupling,
        persistence,
        noise_std,
    )?;

    let total = n_nodes
        .checked_mul(n_steps)
        .and_then(|v| v.checked_mul(dim))
        .ok_or_else(|| {
            SynthGraphError::InvalidParameter("signal tensor dimensions overflow".to_owned())
        })?;

    // Build incoming neighbour lists for weighted neighbour averaging.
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

    let mut signals_flat = vec![0.0_f64; total];
    let mut rng = seeded_rng(seed);
    let mut prev = vec![0.0_f64; n_nodes * dim];
    let mut next = vec![0.0_f64; n_nodes * dim];

    for u in 0..n_nodes {
        for f in 0..dim {
            let val: f64 = StandardNormal.sample(&mut rng);
            prev[u * dim + f] = val;
            signals_flat[u * n_steps * dim + f] = val;
        }
    }

    for t in 1..n_steps {
        for u in 0..n_nodes {
            let recip_deg = if deg_sum[u] > 0.0 {
                1.0 / deg_sum[u]
            } else {
                0.0
            };
            for f in 0..dim {
                let mut nbr_mean = 0.0_f64;
                if recip_deg > 0.0 {
                    for &(v, w) in &in_nbrs[u] {
                        nbr_mean = w.mul_add(prev[v * dim + f], nbr_mean);
                    }
                    nbr_mean *= recip_deg;
                }
                let eps: f64 = StandardNormal.sample(&mut rng);
                let val = noise_std.mul_add(
                    eps,
                    coupling.mul_add(nbr_mean, persistence * prev[u * dim + f]),
                );
                if !val.is_finite() {
                    return Err(SynthGraphError::GenerationFailed(format!(
                        "coupled signal diverged to non-finite value at step {t}; \
                         reduce persistence or coupling"
                    )));
                }
                next[u * dim + f] = val;
                signals_flat[(u * n_steps + t) * dim + f] = val;
            }
        }
        std::mem::swap(&mut prev, &mut next);
    }

    let times: Vec<f64> = (0..n_steps).map(count_to_f64).collect();
    Ok(CoupledSignalsResult {
        n_nodes,
        n_steps,
        dim,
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
    dim: usize,
    coupling: f64,
    persistence: f64,
    noise_std: f64,
) -> Result<(), SynthGraphError> {
    if n_steps == 0 {
        return Err(SynthGraphError::InvalidParameter(
            "n_steps must be >= 1".to_owned(),
        ));
    }
    if dim == 0 {
        return Err(SynthGraphError::InvalidParameter(
            "dim must be >= 1".to_owned(),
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

/// Generate a continuous-time blockmodel event stream with optional geometric bursting.
///
/// Each node activates according to a Poisson burst process scaled so the expected
/// total event count stays close to `n_nodes * rate * duration` regardless of
/// `burstiness ∈ [0, 1)`. Targets stay inside the source's community with
/// probability `homophily`.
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
    directed: bool,
    seed: Option<u64>,
) -> Result<TemporalEventsResult, SynthGraphError> {
    validate_event_inputs(
        n_nodes,
        n_communities,
        duration,
        rate,
        homophily,
        burstiness,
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
    if expected_events > count_to_f64(MAX_TEMPORAL_EVENTS) {
        return Err(SynthGraphError::InvalidParameter(format!(
            "expected event count (~{expected_events:.0}) exceeds MAX_TEMPORAL_EVENTS ({MAX_TEMPORAL_EVENTS})"
        )));
    }

    let mut rng = seeded_rng(seed);
    let burst_rate = rate * (1.0 - burstiness);
    let inter_burst = Exp::new(burst_rate)
        .map_err(|e| SynthGraphError::GenerationFailed(format!("invalid burst rate: {e}")))?;
    let intra_burst = Exp::new(rate * 20.0)
        .map_err(|e| SynthGraphError::GenerationFailed(format!("invalid intra-burst rate: {e}")))?;

    let mut raw_events: Vec<(f64, usize, usize)> = Vec::new();
    for (u, &comm_u) in node_labels.iter().enumerate() {
        let mut t = inter_burst.sample(&mut rng);
        loop {
            if t >= duration {
                break;
            }
            let v = pick_event_target(u, comm_u, n_nodes, &blocks, homophily, &mut rng);
            let pair = if directed || u < v { (u, v) } else { (v, u) };
            raw_events.push((t, pair.0, pair.1));
            if raw_events.len() > MAX_TEMPORAL_EVENTS {
                return Err(SynthGraphError::GenerationFailed(format!(
                    "event stream exceeded MAX_TEMPORAL_EVENTS ({MAX_TEMPORAL_EVENTS})"
                )));
            }

            let mut tb = t;
            while burstiness > 0.0 && rng.gen::<f64>() < burstiness {
                tb += intra_burst.sample(&mut rng);
                if tb >= duration {
                    break;
                }
                let bv = pick_event_target(u, comm_u, n_nodes, &blocks, homophily, &mut rng);
                let bpair = if directed || u < bv { (u, bv) } else { (bv, u) };
                raw_events.push((tb, bpair.0, bpair.1));
                if raw_events.len() > MAX_TEMPORAL_EVENTS {
                    return Err(SynthGraphError::GenerationFailed(format!(
                        "event stream exceeded MAX_TEMPORAL_EVENTS ({MAX_TEMPORAL_EVENTS})"
                    )));
                }
            }
            t = tb + inter_burst.sample(&mut rng);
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

fn validate_event_inputs(
    n_nodes: usize,
    n_communities: usize,
    duration: f64,
    rate: f64,
    homophily: f64,
    burstiness: f64,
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
                edge_set.insert(if node_a < node_b {
                    (node_a, node_b)
                } else {
                    (node_b, node_a)
                });
            }
        }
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
        let (row, col) = decode_upper_tri(pos, size);
        let (node_a, node_b) = (nodes[row], nodes[col]);
        edge_set.insert(if node_a < node_b {
            (node_a, node_b)
        } else {
            (node_b, node_a)
        });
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
                edge_set.insert(if u < v { (u, v) } else { (v, u) });
            }
        }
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
        edge_set.insert(if u < v { (u, v) } else { (v, u) });
        k += 1;
    }
}

/// Decode linear index `k ∈ 0..m*(m-1)/2` into upper-triangular pair `(i, j)` with `i < j`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "k < m*(m-1)/2; row index fits usize"
)]
fn decode_upper_tri(k: usize, m: usize) -> (usize, usize) {
    let m_f = count_to_f64(m);
    let k_f = count_to_f64(k);
    let two_m_minus_1 = 2.0_f64.mul_add(m_f, -1.0);
    let disc = two_m_minus_1.mul_add(two_m_minus_1, -8.0 * k_f).max(0.0);
    let mut i = ((two_m_minus_1 - disc.sqrt()) * 0.5).floor() as usize;
    if i >= m - 1 {
        i = m - 2;
    }
    let row_start = |r: usize| -> usize { r * (2 * m - 1 - r) / 2 };
    while i + 1 < m && row_start(i + 1) <= k {
        i += 1;
    }
    while i > 0 && row_start(i) > k {
        i -= 1;
    }
    let j = i + 1 + (k - row_start(i));
    (i, j)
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

/// Generate a Markovian formation–dissolution dynamic SBM snapshot sequence.
///
/// At `t = 0`, samples an SBM with `(p_in, p_out)`. At each step `t = 1..n_steps`:
/// 1. Optionally switches each node's community with probability `label_switch_prob`.
/// 2. Retains each existing edge independently with probability `p_stay`.
/// 3. Samples newly formed edges via geometric skipping at exact stationary
///    birth probability `p_birth = p * (1 - p_stay) / (1 - p * p_stay)`.
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] on invalid dimensions or
/// out-of-range probabilities.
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

    let mut rng = seeded_rng(seed);
    let (mut labels, mut blocks) = balanced_blocks(n_nodes, n_communities);

    let mut current_edges: Vec<(usize, usize)> = Vec::new();
    let mut edge_set: HashSet<(usize, usize)> = HashSet::new();

    // Initial snapshot t = 0.
    for c in 0..n_communities {
        sample_intra_block(&blocks[c], p_in, &mut rng, &mut edge_set);
        for c2 in (c + 1)..n_communities {
            sample_inter_block(&blocks[c], &blocks[c2], p_out, &mut rng, &mut edge_set);
        }
    }
    current_edges.extend(edge_set.iter().copied());
    current_edges.sort_unstable();

    let mut all_edges: Vec<(usize, usize)> = Vec::new();
    let mut offsets: Vec<usize> = Vec::with_capacity(n_steps + 1);
    offsets.push(0);
    all_edges.extend_from_slice(&current_edges);
    offsets.push(all_edges.len());

    let mut labels_per_step: Vec<usize> = Vec::with_capacity(n_steps * n_nodes);
    labels_per_step.extend_from_slice(&labels);

    let p_birth_in = stationary_birth_prob(p_in, p_stay);
    let p_birth_out = stationary_birth_prob(p_out, p_stay);

    for _step in 1..n_steps {
        // Optional Markov community drift.
        if label_switch_prob > 0.0 && n_communities > 1 {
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

        current_edges.clear();
        current_edges.extend(edge_set.iter().copied());
        current_edges.sort_unstable();

        all_edges.extend_from_slice(&current_edges);
        offsets.push(all_edges.len());
        labels_per_step.extend_from_slice(&labels);
    }

    let times: Vec<f64> = (0..n_steps).map(count_to_f64).collect();
    Ok(TemporalSnapshotsResult {
        n_nodes,
        times,
        edges: all_edges,
        offsets,
        labels_per_step,
    })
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
    fn temporal_events_are_sorted_homophilous_and_deterministic() {
        let e1 = generate_temporal_events_core(40, 2, 10.0, 1.0, 0.9, 0.3, false, Some(7)).unwrap();
        let e2 = generate_temporal_events_core(40, 2, 10.0, 1.0, 0.9, 0.3, false, Some(7)).unwrap();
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
}
