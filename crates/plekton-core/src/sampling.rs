// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Edge samplers and the scaffolding shared by every backbone generator: RNG
//! construction, DC-SBM degree-correction weights, the block-pair sampling
//! loop, and effective homophily — kept in one place so SBM / cSBM / BA stay
//! focused on their distinct algorithm.

use std::{
    collections::BTreeMap,
    sync::atomic::{AtomicBool, Ordering},
};

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Geometric, Pareto, Uniform};

use crate::SynthGraphError;

// Upper-triangle index decode (used by geometric skip sampling)
//
// Maps a linear index flat_idx (0-based) in the upper triangle of an n×n
// matrix to the pair (row, col) with 0 ≤ row < col < matrix_size.
//
// Row `row` contains (matrix_size-1-row) entries. Cumulative count before row:
//   cumul(row) = row*(2*matrix_size-1-row)/2
//
// We binary-search for the largest row s.t. cumul(row) ≤ flat_idx.

/// Maps a flat upper-triangle index to `(row, col)` with `row < col < matrix_size`.
///
/// Delegates to the Verus-verified bijection [`plekton_kernels::upper_tri::decode_upper_tri`].
#[must_use]
pub const fn decode_upper_tri(flat_idx: u64, matrix_size: usize) -> Option<(usize, usize)> {
    plekton_kernels::upper_tri::decode_upper_tri(flat_idx, matrix_size)
}

// Geometric skip sampling helpers (Batagelj & Brandes, Phys. Rev. E 71, 036113,
// 2005, doi:10.1103/PhysRevE.71.036113)
//
// For a Bernoulli(p) process over `total` positions the gap between consecutive
// successes is Geometric(p) — number of failures before the next success.
// Intra-block skips decode `(row, col)` via binary search in `decode_upper_tri`
// (`O(log(block_size))` per edge) while inter-block skips decode in `O(1)`,
// turning `O(N²)` trial-by-trial work into `O(N + E log N + K²)` expected time.
//
// For DC-SBM we use p_max = p_base * max_θ_a * max_θ_b as the proposal and
// accept each candidate with probability p_actual/p_max (rejection sampling).

/// Degree-correction acceptance parameters shared by the intra/inter-block edge
/// samplers. Grouping them keeps both kernel signatures within the argument-count
/// limit and avoids threading the same four values through every call.
#[derive(Clone, Copy)]
struct DcSbmSampling<'a> {
    /// Per-node degree-correction weights θ, indexed by node id.
    theta: &'a [f64],
    /// Base connection probability for the block (pair).
    p_base: f64,
    /// Proposal ceiling, clipped to [0, 1].
    p_max: f64,
    /// Whether degree-correction rejection sampling is active.
    use_dc: bool,
}

/// Samples intra-block edges using geometric skip sampling.
fn sample_intra_block(
    nodes: &[usize],
    sampling: &DcSbmSampling,
    rng: &mut ChaCha8Rng,
    edges: &mut Vec<(i64, i64)>,
) {
    let DcSbmSampling {
        theta,
        p_base,
        p_max,
        use_dc,
    } = *sampling;
    let block_size = nodes.len();
    if block_size < 2 || !(p_max > 0.0 && p_max.is_finite()) {
        return;
    }
    let total = (block_size as u64) * (block_size as u64 - 1) / 2;
    let p_proposal = p_max.min(1.0);
    // `rand_distr::Geometric` divides by `ln(1 - p)` and loops forever when `1 - p == 1`
    // (p ≤ 2⁻⁵⁴). A pair probability below machine epsilon draws zero edges in finite graphs.
    if (1.0 - p_proposal).to_bits() == 1.0_f64.to_bits() {
        return;
    }
    let Ok(geom) = Geometric::new(p_proposal) else {
        return;
    };
    let uniform = Uniform::new(0.0f64, 1.0);

    let mut pair_idx: u64 = geom.sample(rng);
    while pair_idx < total {
        let Some((row, col)) = decode_upper_tri(pair_idx, block_size) else {
            break;
        };
        let node_u = nodes[row];
        let node_v = nodes[col];

        let accept = if use_dc {
            let p_actual = (p_base * theta[node_u] * theta[node_v]).min(1.0);
            p_actual >= p_proposal || uniform.sample(rng) < p_actual / p_proposal
        } else {
            true // p_proposal == p_base, always accept
        };

        if accept {
            let (lo, hi) = if node_u < node_v {
                (node_u, node_v)
            } else {
                (node_v, node_u)
            };
            edges.push((
                i64::try_from(lo).unwrap_or(i64::MAX),
                i64::try_from(hi).unwrap_or(i64::MAX),
            ));
        }

        let gap: u64 = geom.sample(rng);
        pair_idx = match gap
            .checked_add(1)
            .and_then(|step| pair_idx.checked_add(step))
        {
            Some(next) => next,
            None => break,
        };
    }
}

/// Samples inter-block edges between two distinct blocks using geometric skip sampling.
fn sample_inter_block(
    nodes_a: &[usize],
    nodes_b: &[usize],
    sampling: &DcSbmSampling,
    rng: &mut ChaCha8Rng,
    edges: &mut Vec<(i64, i64)>,
) {
    let DcSbmSampling {
        theta,
        p_base,
        p_max,
        use_dc,
    } = *sampling;
    let count_a = nodes_a.len() as u64;
    let count_b = nodes_b.len() as u64;
    let total = count_a * count_b;
    if total == 0 || !(p_max > 0.0 && p_max.is_finite()) {
        return;
    }
    let p_proposal = p_max.min(1.0);
    if (1.0 - p_proposal).to_bits() == 1.0_f64.to_bits() {
        return;
    }
    let Ok(geom) = Geometric::new(p_proposal) else {
        return;
    };
    let uniform = Uniform::new(0.0f64, 1.0);

    let mut pair_idx: u64 = geom.sample(rng);
    while pair_idx < total {
        let (Ok(row), Ok(col)) = (
            usize::try_from(pair_idx / count_b),
            usize::try_from(pair_idx % count_b),
        ) else {
            break;
        };
        let node_u = nodes_a[row];
        let node_v = nodes_b[col];

        let accept = if use_dc {
            let p_actual = (p_base * theta[node_u] * theta[node_v]).min(1.0);
            p_actual >= p_proposal || uniform.sample(rng) < p_actual / p_proposal
        } else {
            true
        };

        if accept {
            let (lo, hi) = if node_u < node_v {
                (node_u, node_v)
            } else {
                (node_v, node_u)
            };
            edges.push((
                i64::try_from(lo).unwrap_or(i64::MAX),
                i64::try_from(hi).unwrap_or(i64::MAX),
            ));
        }

        let gap: u64 = geom.sample(rng);
        pair_idx = match gap
            .checked_add(1)
            .and_then(|step| pair_idx.checked_add(step))
        {
            Some(next) => next,
            None => break,
        };
    }
}

// Shared generator helpers
//
// Small pieces common to the SBM / cSBM / BA backbones. Kept here next to the
// edge samplers so the three generators stay focused on their distinct algorithm
// and share their incidental scaffolding (RNG construction, DC-SBM θ, the
// block-pair sampling loop, effective-homophily) rather than re-implementing it.

/// Largest node count a generator accepts, checked before anything is allocated.
///
/// The temporal generators hold their node × step arrays (labels per snapshot,
/// the signal tensor) to it too. One array this long already takes 800 MB at
/// 8 bytes per value. A larger count is almost always a mistake, such as node
/// ids that were never compacted, and allocating for it would abort the process
/// instead of returning an error.
pub const MAX_NODES: usize = 100_000_000;

/// Largest projected edge count accepted by dense/unbounded generators (BA, cSBM,
/// SBM, `mixing_graph`), matching the 50M ceiling of BTER, Hyperbolic, and AGM.
pub const MAX_GENERATED_EDGES: usize = 50_000_000;

/// Largest node-feature buffer (`n_nodes * feat_dim` `f32` values, ~1 GB) accepted
/// before allocation in cSBM.
pub const MAX_FEATURE_FLOATS: usize = 250_000_000;

/// Refuse `size`, a node count or a temporal node × step size, above [`MAX_NODES`].
pub fn check_size(what: &str, size: usize) -> Result<(), SynthGraphError> {
    if size > MAX_NODES {
        return Err(SynthGraphError::InvalidParameter(format!(
            "{what} ({size}) exceeds MAX_NODES ({MAX_NODES})"
        )));
    }
    Ok(())
}

/// Fails once `stop` is raised, which only plekton's Python bindings do, on Ctrl+C.
pub fn check_stop(stop: &AtomicBool) -> Result<(), SynthGraphError> {
    if stop.load(Ordering::Relaxed) {
        return Err(SynthGraphError::GenerationFailed(
            "stopped by the caller".to_owned(),
        ));
    }
    Ok(())
}

/// Draw `n_nodes` `Pareto(1, gamma - 1)` samples and rescale them to mean `target_mean`
/// using `max_raw` normalisation so heavy tails never overflow intermediate sums.
pub fn draw_pareto_scaled(
    n_nodes: usize,
    target_mean: f64,
    gamma: f64,
    param_name: &str,
    rng: &mut impl rand::Rng,
) -> Result<Vec<f64>, SynthGraphError> {
    let pareto = Pareto::new(1.0, gamma - 1.0).map_err(|e| {
        SynthGraphError::InvalidParameter(format!("invalid {param_name} ({gamma}): {e}"))
    })?;
    let mut raw = Vec::with_capacity(n_nodes);
    let mut max_raw = 0.0_f64;
    for _ in 0..n_nodes {
        let x = pareto.sample(rng);
        if !x.is_finite() || x <= 0.0 {
            return Err(SynthGraphError::GenerationFailed(format!(
                "non-finite Pareto {param_name} draw"
            )));
        }
        if x > max_raw {
            max_raw = x;
        }
        raw.push(x);
    }
    let scaled_sum: f64 = raw.iter().map(|&x| x / max_raw).sum();
    if !scaled_sum.is_finite() || scaled_sum <= 0.0 {
        return Err(SynthGraphError::GenerationFailed(format!(
            "{param_name} normalization failed"
        )));
    }
    let scale = target_mean * plekton_metrics::count_to_f64(n_nodes) / scaled_sum;
    if !scale.is_finite() {
        return Err(SynthGraphError::GenerationFailed(format!(
            "{param_name} normalization overflow"
        )));
    }
    for x in &mut raw {
        *x = (*x / max_raw) * scale;
    }
    Ok(raw)
}

/// Builds the generator PRNG: a `ChaCha8Rng` from a fixed `seed`
/// (`seed_from_u64`) for reproducible output, or from OS entropy when `None`.
/// Centralised so every backbone seeds identically — the load-bearing "same seed
/// ⇒ identical graph" guarantee. `ChaCha8Rng` rather than rand's `SmallRng`,
/// which rand does not promise to be reproducible across platforms or versions.
pub fn seeded_rng(seed: Option<u64>) -> ChaCha8Rng {
    seed.map_or_else(SeedableRng::from_entropy, SeedableRng::seed_from_u64)
}

/// Effective homophily of canonical `(i64, i64)` edges: the fraction whose
/// endpoints share a community label, or `None` for an edgeless graph. No RNG.
///
/// The value comes from `plekton-metrics` — the one implementation the metric
/// API uses too — reached without copying the edges. A negative endpoint, which
/// no generator produces, is an error rather than a sentinel index, and so is an
/// endpoint without a label.
///
/// # Errors
/// [`SynthGraphError::InvalidParameter`] if an endpoint is negative or has no label.
pub fn edge_homophily(
    edges: &[(i64, i64)],
    labels: &[usize],
) -> Result<Option<f64>, SynthGraphError> {
    plekton_metrics::homophily::try_homophily_of(
        edges.iter().map(
            |&(src, dst)| match (usize::try_from(src), usize::try_from(dst)) {
                (Ok(u), Ok(v)) => Ok((u, v)),
                _ => Err(SynthGraphError::InvalidParameter(format!(
                    "edge ({src}, {dst}) has a negative endpoint"
                ))),
            },
        ),
        labels,
    )
}

/// How per-node degree correction θ is obtained.
///
/// Three arms rather than an `Option<f64>` beside an `Option<&[f64]>`, because
/// "drawn from a Pareto" and "supplied by a fit" are mutually exclusive, and a
/// pair of options would let a caller ask for both and leave the tie-break to
/// whichever branch happens to be written first.
#[derive(Debug, Clone, Copy)]
pub enum DegreeCorrection<'theta> {
    /// Plain SBM: every θ = 1. Consumes no RNG values.
    Off,
    /// DC-SBM with θ drawn from Pareto(γ−1). Consumes exactly `n_nodes`
    /// RNG values, in node order.
    Drawn {
        /// The Pareto exponent γ; must be finite and > 2 for a finite mean.
        exponent: f64,
    },
    /// DC-SBM with θ measured per node — a fit, not a draw. Consumes **no**
    /// RNG values, so replacing a drawn θ with a fitted one does not shift every
    /// subsequent draw in the pipeline.
    Supplied(&'theta [f64]),
}

impl DegreeCorrection<'_> {
    /// Whether the sampler applies the θ rejection step at all.
    #[must_use]
    pub const fn is_corrected(&self) -> bool {
        !matches!(*self, Self::Off)
    }
}

fn normalise_block_by_max(
    community_idx: usize,
    community_nodes: &[usize],
    raw: &[f64],
    theta: &mut [f64],
) -> Result<(), SynthGraphError> {
    let max_w = community_nodes
        .iter()
        .map(|&node_idx| raw[node_idx])
        .fold(0.0f64, f64::max);
    if !max_w.is_finite() || max_w <= 0.0 {
        return Err(SynthGraphError::GenerationFailed(format!(
            "theta normalisation failed on block {community_idx}: non-finite max weight"
        )));
    }
    let scaled_sum: f64 = community_nodes
        .iter()
        .map(|&node_idx| raw[node_idx] / max_w)
        .sum();
    let scaled_mean = scaled_sum / plekton_metrics::count_to_f64(community_nodes.len());
    if !scaled_mean.is_finite() || scaled_mean <= 0.0 {
        return Err(SynthGraphError::GenerationFailed(format!(
            "theta normalisation failed on block {community_idx}"
        )));
    }
    for &node_idx in community_nodes {
        theta[node_idx] = (raw[node_idx] / max_w) / scaled_mean;
    }
    Ok(())
}

/// Computes the DC-SBM degree-correction weights θ and the per-block maximum θ
/// used as the rejection-sampling ceiling, shared by SBM and cSBM.
///
/// [`DegreeCorrection::Off`] is the plain-SBM identity (all θ = 1).
/// [`DegreeCorrection::Drawn`] draws `n_nodes` Pareto(γ−1) samples from `rng`.
/// [`DegreeCorrection::Supplied`] takes the caller's vector. The `Drawn` and
/// `Supplied` arms both normalise each block to unit mean, so block connection
/// probabilities stay on target.
///
/// **Normalising a supplied θ is a gauge fix, not an edit of a measurement.**
/// The sampler uses `B[a,b]·θ_i·θ_j`, in which only θ's *shape within a
/// block* is identifiable: any per-block rescaling of θ is absorbed by `B`.
/// Passing θ and 3·θ therefore yields the same graph, and a test says so.
///
/// Draws exactly `n_nodes` RNG values in node order in the `Drawn` case and none
/// in the `Off` or `Supplied` cases — the calling generators rely on that exact
/// consumption.
///
/// # Errors
/// Returns [`SynthGraphError`] if the Pareto distribution cannot be built, if any
/// block is empty (defensive — callers enforce `n_communities ≤ n_nodes`), or
/// if a supplied θ has the wrong length, holds a non-finite or negative entry,
/// or has a block summing to zero, which no rescaling brings to unit mean.
pub fn compute_dc_theta(
    correction: DegreeCorrection<'_>,
    n_nodes: usize,
    labels: &[usize],
    block_nodes: &[Vec<usize>],
    rng: &mut ChaCha8Rng,
) -> Result<(Vec<f64>, Vec<f64>), SynthGraphError> {
    let n_communities = block_nodes.len();
    let raw: Vec<f64> = match correction {
        DegreeCorrection::Off => {
            return Ok((vec![1.0f64; n_nodes], vec![1.0f64; n_communities]));
        }
        DegreeCorrection::Drawn { exponent } => {
            let pareto = Pareto::new(1.0, exponent - 1.0).map_err(|pareto_err| {
                SynthGraphError::GenerationFailed(format!("Pareto dist error: {pareto_err}"))
            })?;
            let mut draws = Vec::with_capacity(n_nodes);
            for _ in 0..n_nodes {
                let val = pareto.sample(rng);
                if !val.is_finite() || val <= 0.0 {
                    return Err(SynthGraphError::GenerationFailed(
                        "non-finite Pareto degree-correction draw".into(),
                    ));
                }
                draws.push(val);
            }
            draws
        }
        DegreeCorrection::Supplied(supplied) => {
            if supplied.len() != n_nodes {
                return Err(SynthGraphError::InvalidParameter(format!(
                    "supplied theta must have one entry per node (n_nodes={n_nodes}), got {}",
                    supplied.len()
                )));
            }
            if let Some(bad) = supplied
                .iter()
                .position(|weight| !weight.is_finite() || *weight < 0.0)
            {
                return Err(SynthGraphError::InvalidParameter(format!(
                    "supplied theta[{bad}]={} is not a finite non-negative weight",
                    supplied[bad]
                )));
            }
            supplied.to_vec()
        }
    };

    for (community_idx, community_nodes) in block_nodes.iter().enumerate() {
        if community_nodes.is_empty() {
            return Err(SynthGraphError::InvalidParameter(format!(
                "block {community_idx} has no nodes; cannot normalise DC-SBM theta \
                 (ensure n_communities ≤ n_nodes)"
            )));
        }
    }
    let mut block_sum = vec![0.0f64; n_communities];
    for (node_idx, &community) in labels.iter().enumerate() {
        block_sum[community] += raw[node_idx];
    }
    if let Some(flat) = block_sum.iter().position(|sum| *sum <= 0.0) {
        return Err(SynthGraphError::InvalidParameter(format!(
            "theta sums to {} over block {flat}; no rescaling gives it unit mean",
            block_sum[flat]
        )));
    }
    let block_mean: Vec<f64> = (0..n_communities)
        .map(|community_idx| {
            block_sum[community_idx]
                / plekton_metrics::count_to_f64(block_nodes[community_idx].len())
        })
        .collect();
    // Handle extreme supplied scales where block_sum overflowed to +inf or
    // block_mean underflowed to 0.0 by rescaling that block by its max weight
    // first. Normal blocks take the exact original division so goldens stay bit-identical.
    let mut theta = vec![0.0f64; n_nodes];
    for (community_idx, community_nodes) in block_nodes.iter().enumerate() {
        let mean = block_mean[community_idx];
        if mean > 0.0 && mean.is_finite() {
            for &node_idx in community_nodes {
                theta[node_idx] = raw[node_idx] / mean;
            }
        } else {
            normalise_block_by_max(community_idx, community_nodes, &raw, &mut theta)?;
        }
    }
    let block_max_theta: Vec<f64> = (0..n_communities)
        .map(|community_idx| {
            block_nodes[community_idx]
                .iter()
                .map(|&node_idx| theta[node_idx])
                .fold(0.0f64, f64::max)
        })
        .collect();
    Ok((theta, block_max_theta))
}

/// Derives `(p_in, p_out)` matching target `homophily` and `avg_degree` over
/// arbitrary block sizes. See [`edge_probs_from_sums`].
pub fn block_edge_probs(
    block_sizes: &[usize],
    n_nodes: usize,
    homophily: f64,
    avg_degree: f64,
) -> Result<(f64, f64), SynthGraphError> {
    let sum_sk_sk1: f64 = block_sizes
        .iter()
        .map(|&block_size| {
            let sf = plekton_metrics::count_to_f64(block_size);
            sf * (sf - 1.0)
        })
        .sum();
    let sum_sk2: f64 = block_sizes
        .iter()
        .map(|&block_size| {
            let sf = plekton_metrics::count_to_f64(block_size);
            sf * sf
        })
        .sum();
    edge_probs_from_sums(n_nodes, sum_sk_sk1, sum_sk2, homophily, avg_degree)
}

/// `(p_in, p_out)` from the sums of `s(s-1)` and `s²` over the block sizes `s`.
///
/// With one community, or only communities of one node, pairs exist on one side only:
/// every edge goes there and `avg_degree` is still met.
///
/// Uses two separate floating-point operations for `n_float * n_float - sum_sk2`
/// (no fused `mul_add`) so determinism goldens stay bit-identical.
///
/// # Errors
/// [`SynthGraphError::InvalidParameter`] if a probability would exceed 1.
#[allow(
    clippy::suboptimal_flops,
    reason = "preserves exact two-op IEEE rounding for determinism goldens"
)]
pub fn edge_probs_from_sums(
    n_nodes: usize,
    sum_sk_sk1: f64,
    sum_sk2: f64,
    homophily: f64,
    avg_degree: f64,
) -> Result<(f64, f64), SynthGraphError> {
    let n_float = plekton_metrics::count_to_f64(n_nodes);
    let n_squared = n_float * n_float;
    let cross_pairs = n_squared - sum_sk2;
    let share_in = if cross_pairs <= 0.0 {
        1.0
    } else if sum_sk_sk1 <= 0.0 {
        0.0
    } else {
        homophily
    };
    let probability = |share: f64, pairs: f64| {
        if share * avg_degree > 0.0 {
            share * avg_degree * n_float / pairs
        } else {
            0.0
        }
    };
    let p_in = probability(share_in, sum_sk_sk1);
    let p_out = probability(1.0 - share_in, cross_pairs);
    let largest = p_in.max(p_out);
    // The margin accepts a request exactly at the limit despite rounding.
    if largest > 1.0 + 1e-9 {
        return Err(SynthGraphError::InvalidParameter(format!(
            "avg_degree ({avg_degree}) cannot be reached with homophily {homophily} and these \
             communities: an edge probability would be {largest:.3}; the largest reachable \
             avg_degree is {}",
            avg_degree / largest
        )));
    }
    Ok((p_in.min(1.0), p_out.min(1.0)))
}

/// Exact IEEE-754 binary exponent `⌊log2(weight)⌋` for a positive finite weight.
///
/// Used to group nodes into dyadic buckets `[2^r, 2^(r+1))` so every pair of
/// buckets has acceptance probability strictly `> 1/4` under DC-SBM rejection
/// sampling.
#[inline]
fn dyadic_bucket_key(weight: f64) -> i32 {
    let raw_exp = u16::try_from((weight.to_bits() >> 52) & 0x7ff).unwrap_or(0);
    i32::from(raw_exp) - 1023
}

/// Partitions a block's positive-weight nodes into dyadic θ buckets
/// `(nodes_in_bucket, bucket_max_theta)`, ordered deterministically by binary
/// exponent ascending (and original node order within each bucket).
///
/// Nodes with `theta == 0` are omitted because their edge probability is zero.
fn partition_dyadic_buckets(nodes: &[usize], theta: &[f64]) -> Vec<(Vec<usize>, f64)> {
    let mut by_exp: BTreeMap<i32, (Vec<usize>, f64)> = BTreeMap::new();
    for &node_idx in nodes {
        let weight = theta[node_idx];
        if weight <= 0.0 || !weight.is_finite() {
            continue;
        }
        let exp = dyadic_bucket_key(weight);
        let entry = by_exp.entry(exp).or_insert_with(|| (Vec::new(), 0.0_f64));
        entry.0.push(node_idx);
        if weight > entry.1 {
            entry.1 = weight;
        }
    }
    by_exp.into_values().collect()
}

/// Samples every block pair `(a, b)` with `a ≤ b`, appending canonical edges
/// (`src < dst`) to `edges`.
///
/// `p_base_for(a, b)` supplies the block-pair connection probability
/// (`p_in`/`p_out` for SBM, the `B`-matrix entry for cSBM); zero-probability and
/// DC-ceiling-zero pairs are skipped.
///
/// When `use_dc` is `false`, runs plain geometric skip sampling in
/// `O(N + E log N + K²)` expected time (`O(log(block_size))` per intra-block
/// edge for upper-triangle index decoding, `O(1)` per inter-block edge).
/// When `use_dc` is `true`, partitions each block into dyadic weight buckets
/// `[2^r, 2^(r+1))` so that every bucket-pair proposal has exact acceptance
/// probability `> 1/4`, yielding exact `Bernoulli(min(1, p_base · θ_u · θ_v))`
/// sampling in `O(N + E log N + K² log² N)` expected time (instead of `O(N²)`
/// under heavy tails).
///
/// Iterates in a fixed deterministic order so RNG consumption — and the emitted
/// edge order — is reproducible across platforms. Skips the `O(K²)` inter-block
/// scan when `intra_only` is `true` (e.g. uniform `p_out == 0.0`).
#[allow(
    clippy::too_many_arguments,
    reason = "internal block-loop helper sharing exact sampler state"
)]
pub fn sample_all_blocks_inner(
    block_nodes: &[Vec<usize>],
    theta: &[f64],
    block_max_theta: &[f64],
    use_dc: bool,
    intra_only: bool,
    p_base_for: impl Fn(usize, usize) -> f64,
    rng: &mut ChaCha8Rng,
    edges: &mut Vec<(i64, i64)>,
) {
    let n_communities = block_nodes.len();
    if !use_dc {
        for block_a in 0..n_communities {
            let b_end = if intra_only {
                block_a + 1
            } else {
                n_communities
            };
            for block_b in block_a..b_end {
                let p_base = p_base_for(block_a, block_b);
                if !(p_base > 0.0 && p_base.is_finite()) {
                    continue;
                }
                let sampling = DcSbmSampling {
                    theta,
                    p_base,
                    p_max: p_base,
                    use_dc: false,
                };
                if block_a == block_b {
                    sample_intra_block(&block_nodes[block_a], &sampling, rng, edges);
                } else {
                    sample_inter_block(
                        &block_nodes[block_a],
                        &block_nodes[block_b],
                        &sampling,
                        rng,
                        edges,
                    );
                }
            }
        }
        return;
    }

    let block_buckets: Vec<Vec<(Vec<usize>, f64)>> = block_nodes
        .iter()
        .map(|nodes| partition_dyadic_buckets(nodes, theta))
        .collect();

    for block_a in 0..n_communities {
        let b_end = if intra_only {
            block_a + 1
        } else {
            n_communities
        };
        for block_b in block_a..b_end {
            let p_base = p_base_for(block_a, block_b);
            if p_base <= 0.0 {
                continue;
            }
            if block_max_theta[block_a] <= 0.0 || block_max_theta[block_b] <= 0.0 {
                continue;
            }
            if block_a == block_b {
                let buckets = &block_buckets[block_a];
                for idx_r in 0..buckets.len() {
                    let (ref nodes_r, max_r) = buckets[idx_r];
                    let p_max = (p_base * max_r * max_r).min(1.0);
                    if p_max > 0.0 {
                        let sampling = DcSbmSampling {
                            theta,
                            p_base,
                            p_max,
                            use_dc: true,
                        };
                        sample_intra_block(nodes_r, &sampling, rng, edges);
                    }
                    for (nodes_s, max_s) in &buckets[(idx_r + 1)..] {
                        let p_max = (p_base * max_r * *max_s).min(1.0);
                        if p_max > 0.0 {
                            let sampling = DcSbmSampling {
                                theta,
                                p_base,
                                p_max,
                                use_dc: true,
                            };
                            sample_inter_block(nodes_r, nodes_s, &sampling, rng, edges);
                        }
                    }
                }
            } else {
                for (nodes_r, max_r) in &block_buckets[block_a] {
                    for (nodes_s, max_s) in &block_buckets[block_b] {
                        let p_max = (p_base * *max_r * *max_s).min(1.0);
                        if p_max > 0.0 {
                            let sampling = DcSbmSampling {
                                theta,
                                p_base,
                                p_max,
                                use_dc: true,
                            };
                            sample_inter_block(nodes_r, nodes_s, &sampling, rng, edges);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_upper_tri_n2_k0() {
        assert_eq!(decode_upper_tri(0, 2), Some((0, 1)));
    }

    #[test]
    fn decode_upper_tri_n4_all_entries() {
        let expected = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        for (flat_idx, &(expected_row, expected_col)) in expected.iter().enumerate() {
            assert_eq!(
                decode_upper_tri(flat_idx as u64, 4),
                Some((expected_row, expected_col)),
                "flat_idx={flat_idx} should map to ({expected_row},{expected_col})"
            );
        }
    }

    #[test]
    fn decode_upper_tri_last_entry_n3() {
        assert_eq!(decode_upper_tri(2, 3), Some((1, 2)));
    }

    #[test]
    fn sub_epsilon_probability_terminates_without_edges() {
        let mut rng = seeded_rng(Some(1));
        let mut edges = Vec::new();
        let sampling = DcSbmSampling {
            theta: &[],
            p_base: 1e-20,
            p_max: 1e-20,
            use_dc: false,
        };
        sample_intra_block(&[0, 1, 2, 3], &sampling, &mut rng, &mut edges);
        sample_inter_block(&[0, 1], &[2, 3], &sampling, &mut rng, &mut edges);
        assert_eq!(edges, [] as [(i64, i64); 0]);
    }

    #[test]
    fn compute_dc_theta_handles_extreme_supplied_scales_without_nan() -> Result<(), SynthGraphError>
    {
        let mut rng = seeded_rng(Some(7));
        let labels = [0, 0, 1, 1];
        let blocks = vec![vec![0, 1], vec![2, 3]];
        let supplied = [1e308, 1e308, 1e-308, 3e-308];
        let (theta, max_theta) = compute_dc_theta(
            DegreeCorrection::Supplied(&supplied),
            4,
            &labels,
            &blocks,
            &mut rng,
        )?;
        assert!(theta.iter().all(|t| t.is_finite() && *t > 0.0));
        assert!(max_theta.iter().all(|m| m.is_finite() && *m >= 1.0));
        assert!((theta[0] - 1.0).abs() < 1e-12);
        assert!((theta[2] - 0.5).abs() < 1e-12);
        assert!((theta[3] - 1.5).abs() < 1e-12);
        Ok(())
    }
}
