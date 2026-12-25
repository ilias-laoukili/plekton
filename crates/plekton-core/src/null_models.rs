// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Degree-preserving null models and Rayon-parallelised Monte Carlo significance tests.
//!
//! Provides:
//! - [`is_graphical`]: exact `O(N log N)` Erdős–Gallai graphicability test.
//! - [`configuration_model_simple`]: simple undirected graph realising an exact
//!   degree sequence (Havel–Hakimi realisation + Maslov–Sneppen edge-swap mixing).
//! - [`rewire_degree_preserving`]: Maslov–Sneppen double-edge swap rewiring
//!   preserving the exact degree sequence without self-loops or parallel edges
//!   (S. Maslov & K. Sneppen, *Science* 296(5569), 910–913, 2002,
//!   DOI `10.1126/science.1065103`).
//! - [`null_distribution`]: Rayon-parallelised Monte Carlo null distribution
//!   whose per-replica RNG stream (`ChaCha8Rng::seed_from_u64(seed)` with
//!   `set_stream(r as u64)`) guarantees bit-identical results regardless of
//!   thread count.

use std::{collections::HashSet, sync::atomic::AtomicBool};

use plekton_metrics::{
    assortativity::degree_assortativity,
    clustering::compute_clustering_coefficient,
    count_to_f64,
    homophily::{adjusted_homophily, compute_homophily, label_informativeness, node_homophily},
    stop,
    transitivity::transitivity,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

use crate::{
    sampling::{check_size, check_stop, seeded_rng},
    SynthGraphError,
};

/// Default Maslov–Sneppen mixing multiplier (`10 * n_edges` swap attempts).
pub const DEFAULT_SWAP_MULTIPLIER: usize = 10;

/// Most swap attempts a null model accepts on a graph of up to 100,000 edges.
const MAX_SWAPS: usize = 100_000_000;

/// Swap attempts per edge accepted on larger graphs: ten times the usual 100.
const MAX_SWAPS_PER_EDGE: usize = 1_000;

/// Upper bound on the edges [`configuration_model_simple`] realises, checked
/// on `sum(degrees) / 2` before anything is allocated.
pub const MAX_CONFIGURATION_EDGES: usize = 50_000_000;

/// Built-in structural / homophily metrics evaluated inside [`null_distribution`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NullMetric {
    /// Mean local clustering coefficient.
    Clustering,
    /// Global transitivity (`3 * triangles / open_triplets`).
    Transitivity,
    /// Newman's degree assortativity `r`.
    Assortativity,
    /// Edge homophily (requires `labels`).
    Homophily,
    /// Node homophily (requires `labels`).
    NodeHomophily,
    /// Degree-adjusted homophily (requires `labels`).
    AdjustedHomophily,
    /// Label informativeness `I(y_u; y_v) / H(y)` (requires `labels`).
    LabelInformativeness,
}

impl NullMetric {
    /// Whether this metric requires per-node `labels`.
    #[must_use]
    pub const fn requires_labels(self) -> bool {
        matches!(
            self,
            Self::Homophily
                | Self::NodeHomophily
                | Self::AdjustedHomophily
                | Self::LabelInformativeness
        )
    }

    fn evaluate(
        self,
        n_nodes: usize,
        edges: &[(usize, usize)],
        labels: Option<&[usize]>,
    ) -> Result<Option<f64>, SynthGraphError> {
        Ok(match self {
            Self::Clustering => compute_clustering_coefficient(n_nodes, edges),
            Self::Transitivity => transitivity(n_nodes, edges),
            Self::Assortativity => degree_assortativity(n_nodes, edges),
            Self::Homophily => labels
                .map(|l| compute_homophily(edges, l))
                .transpose()?
                .flatten(),
            Self::NodeHomophily => labels.and_then(|l| node_homophily(n_nodes, edges, l)),
            Self::AdjustedHomophily => labels
                .map(|l| adjusted_homophily(edges, l))
                .transpose()?
                .flatten(),
            Self::LabelInformativeness => labels
                .map(|l| label_informativeness(edges, l))
                .transpose()?
                .flatten(),
        })
    }
}

/// Summary of a degree-preserving Monte Carlo null distribution.
///
/// Undefined quantities (e.g. `z_score` when `std == 0`, or p-values when
/// `observed` is `None` or no valid null replicas exist) are always `None`,
/// never fabricated `0.0`.
#[derive(Debug, Clone, PartialEq)]
pub struct NullDistributionResult {
    /// Metric evaluated on the observed input graph.
    pub observed: Option<f64>,
    /// Metric evaluated on each null replica (`None` when undefined on that replica).
    pub samples: Vec<Option<f64>>,
    /// Number of finite non-`None` null samples.
    pub n_valid: usize,
    /// Mean of finite null samples.
    pub mean: Option<f64>,
    /// Sample standard deviation (`ddof = 1`) of finite null samples (`None` if `n_valid < 2`).
    pub std: Option<f64>,
    /// Standardised effect size `(observed - mean) / std` (`None` if `std` is `None` or `<= 0`).
    pub z_score: Option<f64>,
    /// Two-sided Monte Carlo p-value `(count(|s - mean| >= |obs - mean|) + 1) / (n_valid + 1)`.
    pub p_two_sided: Option<f64>,
    /// Right-tail Monte Carlo p-value `(count(s >= obs) + 1) / (n_valid + 1)`.
    pub p_greater: Option<f64>,
    /// Left-tail Monte Carlo p-value `(count(s <= obs) + 1) / (n_valid + 1)`.
    pub p_less: Option<f64>,
}

/// Test whether `degrees` is realisable by a simple undirected graph using the
/// exact Erdős–Gallai theorem in `O(N log N)` time and `O(N)` memory.
///
/// # Examples
/// ```
/// use plekton::is_graphical;
///
/// assert!(is_graphical(&[2, 2, 2]));       // triangle
/// assert!(!is_graphical(&[3, 3, 1, 1]));   // non-graphical
/// assert!(!is_graphical(&[1, 1, 1]));      // odd degree sum
/// ```
#[must_use]
pub fn is_graphical(degrees: &[usize]) -> bool {
    let mut sorted = degrees.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    plekton_kernels::graphical::is_graphical_sorted_desc(&sorted)
}

/// Canonicalise an undirected edge pair `(u, v)` as `(min, max)`.
#[inline]
const fn canon(u: usize, v: usize) -> (usize, usize) {
    plekton_kernels::canonical::canon_edge(u, v)
}

/// Validate that `edges` forms a simple undirected graph over `0..n_nodes` and
/// return canonical `(u < v)` pairs without mutating the caller's slice.
fn validate_simple_undirected(
    n_nodes: usize,
    edges: &[(usize, usize)],
) -> Result<Vec<(usize, usize)>, SynthGraphError> {
    let mut seen: HashSet<(usize, usize)> = HashSet::with_capacity(edges.len());
    let mut out = Vec::with_capacity(edges.len());
    for &(u, v) in edges {
        if u >= n_nodes || v >= n_nodes {
            return Err(SynthGraphError::InvalidParameter(format!(
                "edge ({u}, {v}) references a node outside 0..{n_nodes}"
            )));
        }
        if u == v {
            return Err(SynthGraphError::InvalidParameter(format!(
                "self-loop ({u}, {v}) is not allowed in simple undirected null models"
            )));
        }
        let pair = canon(u, v);
        if !seen.insert(pair) {
            return Err(SynthGraphError::InvalidParameter(format!(
                "duplicate edge ({}, {}) is not allowed in simple undirected null models",
                pair.0, pair.1
            )));
        }
        out.push(pair);
    }
    Ok(out)
}

/// Build an exact simple undirected graph realising `degrees` via the
/// Verus-verified `O(E log N)` Havel–Hakimi kernel.
///
/// Caller must have already verified `is_graphical(degrees)`.
fn havel_hakimi(degrees: &[usize]) -> Result<Vec<(usize, usize)>, SynthGraphError> {
    let mut edges =
        plekton_kernels::havel_hakimi::havel_hakimi_realize(degrees).ok_or_else(|| {
            SynthGraphError::InvalidParameter("degree sequence is not graphical".to_owned())
        })?;
    edges.sort_unstable();
    Ok(edges)
}

/// `n_swaps`, or `10 * E` when it is `None`; refused above both [`MAX_SWAPS`] and
/// [`MAX_SWAPS_PER_EDGE`] times the number of edges.
fn swap_attempts(n_swaps: Option<usize>, n_edges: usize) -> Result<usize, SynthGraphError> {
    let Some(n_swaps) = n_swaps else {
        return Ok(DEFAULT_SWAP_MULTIPLIER.saturating_mul(n_edges));
    };
    let max = MAX_SWAPS.max(MAX_SWAPS_PER_EDGE.saturating_mul(n_edges));
    if n_swaps > max {
        return Err(SynthGraphError::InvalidParameter(format!(
            "n_swaps must be <= {max} (the larger of 10^8 and 1000 per edge), got {n_swaps}"
        )));
    }
    Ok(n_swaps)
}

/// Run `n_swaps` Maslov–Sneppen double-edge swap attempts in place on a
/// canonical simple undirected edge list using `rng`.
///
/// Fails once `stop` is raised.
fn maslov_sneppen_mix(
    canonical_edges: &[(usize, usize)],
    n_swaps: usize,
    rng: &mut ChaCha8Rng,
    stop: &AtomicBool,
) -> Result<Vec<(usize, usize)>, SynthGraphError> {
    check_stop(stop)?; // also between replicas that ask for no swap
    let n_edges = canonical_edges.len();
    let mut edge_list = canonical_edges.to_vec();
    if n_edges < 2 || n_swaps == 0 {
        return Ok(edge_list);
    }

    let mut edge_set: HashSet<(usize, usize)> = edge_list.iter().copied().collect();

    for _ in 0..n_swaps {
        check_stop(stop)?;
        let idx1 = rng.gen_range(0..n_edges);
        let raw_idx2 = rng.gen_range(0..(n_edges - 1));
        let idx2 = if raw_idx2 >= idx1 {
            raw_idx2 + 1
        } else {
            raw_idx2
        };

        let edge1 = edge_list[idx1];
        let edge2 = edge_list[idx2];

        // Randomly pick between the two cross-pairings to preserve detailed balance
        // using the Verus-verified degree- and simplicity-preserving swap kernel.
        let Some((next1, next2)) =
            plekton_kernels::swap::try_double_edge_swap(edge1, edge2, rng.gen::<bool>())
        else {
            continue;
        };
        if edge_set.contains(&next1) || edge_set.contains(&next2) {
            continue;
        }

        edge_set.remove(&edge1);
        edge_set.remove(&edge2);
        edge_set.insert(next1);
        edge_set.insert(next2);
        edge_list[idx1] = next1;
        edge_list[idx2] = next2;
    }

    edge_list.sort_unstable();
    Ok(edge_list)
}

/// Generate a simple undirected graph realising `degrees` exactly, mixed via
/// Maslov–Sneppen degree-preserving edge swaps.
///
/// Validates graphicability via [`is_graphical`] before allocating edge
/// buffers. Defaults to `10 * E` swap attempts when `n_swaps` is `None`.
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] if `degrees` is not graphical,
/// holds more than [`MAX_NODES`](crate::MAX_NODES) nodes, or asks for more than
/// [`MAX_CONFIGURATION_EDGES`] edges, or if `n_swaps` is above the larger of
/// 10^8 and 1000 per edge.
pub fn configuration_model_simple(
    degrees: &[usize],
    n_swaps: Option<usize>,
    seed: Option<u64>,
) -> Result<Vec<(usize, usize)>, SynthGraphError> {
    check_size("n_nodes", degrees.len())?;
    let n_edges = degrees.iter().map(|&d| d as u128).sum::<u128>() / 2;
    if n_edges > MAX_CONFIGURATION_EDGES as u128 {
        return Err(SynthGraphError::InvalidParameter(format!(
            "degree sequence asks for {n_edges} edges, more than MAX_CONFIGURATION_EDGES \
             ({MAX_CONFIGURATION_EDGES})"
        )));
    }
    if !is_graphical(degrees) {
        return Err(SynthGraphError::InvalidParameter(
            "degree sequence is not graphical (fails Erdős–Gallai / even-sum check)".to_owned(),
        ));
    }
    let initial = havel_hakimi(degrees)?;
    let swaps = swap_attempts(n_swaps, initial.len())?;
    let mut rng = seeded_rng(seed);
    maslov_sneppen_mix(&initial, swaps, &mut rng, &stop::flag())
}

/// Rewire a simple undirected graph while preserving every node's exact degree
/// via Maslov–Sneppen double-edge swaps (`n_swaps` swap attempts, defaulting to
/// `10 * E`).
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] if any edge endpoint is out of
/// range, if `edges` contains self-loops or duplicate edges, or if `n_swaps` is
/// above the larger of 10^8 and 1000 per edge.
pub fn rewire_degree_preserving(
    n_nodes: usize,
    edges: &[(usize, usize)],
    n_swaps: Option<usize>,
    seed: Option<u64>,
) -> Result<Vec<(usize, usize)>, SynthGraphError> {
    let canonical = validate_simple_undirected(n_nodes, edges)?;
    let swaps = swap_attempts(n_swaps, canonical.len())?;
    let mut rng = seeded_rng(seed);
    maslov_sneppen_mix(&canonical, swaps, &mut rng, &stop::flag())
}

/// Maximum total edges materialised in a single [`rewire_degree_preserving_batch`] call.
pub const MAX_NULL_BATCH_EDGES: usize = 50_000_000;

/// Generate `n_samples` degree-preserving rewirings in parallel with Rayon.
///
/// Replica `r ∈ 0..n_samples` uses `ChaCha8Rng::seed_from_u64(seed)` on stream
/// `r as u64`, so the returned batch is bit-identical regardless of thread count.
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] if `n_samples == 0`, if `n_nodes`
/// exceeds [`MAX_NODES`](crate::MAX_NODES), if `n_samples * edges.len()` exceeds
/// [`MAX_NULL_BATCH_EDGES`], if `n_swaps` is above the larger of 10^8 and 1000 per edge, or if
/// `edges` is not a valid simple undirected graph on `0..n_nodes`.
pub fn rewire_degree_preserving_batch(
    n_nodes: usize,
    edges: &[(usize, usize)],
    n_samples: usize,
    n_swaps: Option<usize>,
    seed: u64,
) -> Result<Vec<Vec<(usize, usize)>>, SynthGraphError> {
    rewire_degree_preserving_batch_with_offset(n_nodes, edges, n_samples, n_swaps, seed, 0)
}

/// Generate `n_samples` degree-preserving rewirings starting at RNG stream `stream_offset`.
///
/// # Errors
/// Same error conditions as [`rewire_degree_preserving_batch`].
pub fn rewire_degree_preserving_batch_with_offset(
    n_nodes: usize,
    edges: &[(usize, usize)],
    n_samples: usize,
    n_swaps: Option<usize>,
    seed: u64,
    stream_offset: u64,
) -> Result<Vec<Vec<(usize, usize)>>, SynthGraphError> {
    check_size("n_nodes", n_nodes)?;
    if n_samples == 0 {
        return Err(SynthGraphError::InvalidParameter(
            "n_samples must be >= 1, got 0".to_owned(),
        ));
    }
    if n_samples > MAX_NULL_BATCH_EDGES {
        return Err(SynthGraphError::InvalidParameter(format!(
            "n_samples ({n_samples}) exceeds MAX_NULL_BATCH_EDGES ({MAX_NULL_BATCH_EDGES})"
        )));
    }
    if plekton_kernels::budget::check_product_budget(n_samples, edges.len(), MAX_NULL_BATCH_EDGES)
        .is_none()
    {
        return Err(SynthGraphError::InvalidParameter(format!(
            "rewire batch of {n_samples} × {} edges exceeds MAX_NULL_BATCH_EDGES ({MAX_NULL_BATCH_EDGES})",
            edges.len()
        )));
    }
    let canonical = validate_simple_undirected(n_nodes, edges)?;
    let swaps = swap_attempts(n_swaps, canonical.len())?;

    let stop = stop::flag();
    (0..n_samples)
        .into_par_iter()
        .map(|replica| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            rng.set_stream(stream_offset.wrapping_add(replica as u64));
            maslov_sneppen_mix(&canonical, swaps, &mut rng, &stop)
        })
        .collect()
}

/// Summarise an observed metric value against Monte Carlo null samples.
#[must_use]
pub fn summarise_null_samples(
    observed: Option<f64>,
    samples: Vec<Option<f64>>,
) -> NullDistributionResult {
    let valid: Vec<f64> = samples
        .iter()
        .filter_map(|&v| v.filter(|x| x.is_finite()))
        .collect();
    let n_valid = valid.len();
    let all_equal = valid
        .first()
        .is_some_and(|&first| valid.iter().all(|&x| x.to_bits() == first.to_bits()));

    let (mean, std) = if n_valid == 0 {
        (None, None)
    } else if all_equal {
        (Some(valid[0]), (n_valid >= 2).then_some(0.0))
    } else {
        // Scale by `max_abs` before Welford so extreme finite values (e.g. ±1e308)
        // never overflow `delta * delta2` to NaN or +inf.
        let max_abs = valid.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        let scale = if max_abs > 0.0 { max_abs } else { 1.0 };
        let mut m = 0.0_f64;
        let mut m2 = 0.0_f64;
        for (idx, &x) in valid.iter().enumerate() {
            let xs = x / scale;
            let delta = xs - m;
            m += delta / count_to_f64(idx + 1);
            let delta2 = xs - m;
            m2 = delta.mul_add(delta2, m2);
        }
        let mean_val = m * scale;
        let s = (n_valid >= 2)
            .then(|| (m2 / count_to_f64(n_valid - 1)).sqrt() * scale)
            .filter(|v| v.is_finite());
        (mean_val.is_finite().then_some(mean_val), s)
    };
    let obs_finite = observed.filter(|x| x.is_finite());
    let z_score = match (obs_finite, mean, std) {
        (Some(obs), Some(m), Some(s)) if s > 0.0 => Some((obs - m) / s).filter(|z| z.is_finite()),
        _ => None,
    };

    let (p_two_sided, p_greater, p_less) = match (obs_finite, mean) {
        (Some(obs), Some(m)) if n_valid > 0 => {
            let denom = count_to_f64(n_valid + 1);
            let obs_dev = (obs - m).abs();
            let mut ge = 0usize;
            let mut le = 0usize;
            let mut two = 0usize;
            for &s in &valid {
                if s >= obs {
                    ge += 1;
                }
                if s <= obs {
                    le += 1;
                }
                if (s - m).abs() >= obs_dev {
                    two += 1;
                }
            }
            (
                Some(count_to_f64(two + 1) / denom),
                Some(count_to_f64(ge + 1) / denom),
                Some(count_to_f64(le + 1) / denom),
            )
        }
        _ => (None, None, None),
    };

    NullDistributionResult {
        observed: obs_finite,
        samples,
        n_valid,
        mean,
        std,
        z_score,
        p_two_sided,
        p_greater,
        p_less,
    }
}

/// Evaluate a built-in [`NullMetric`] over `n_samples` degree-preserving
/// Maslov–Sneppen null graphs in parallel with Rayon.
///
/// Each replica `r ∈ 0..n_samples` uses `ChaCha8Rng::seed_from_u64(seed)` with
/// `set_stream(r as u64)`, guaranteeing bit-identical outputs regardless of
/// `RAYON_NUM_THREADS`.
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] if `n_samples == 0`, if
/// `edges` is invalid, if `n_swaps` is above the larger of 10^8 and 1000 per
/// edge, or if `metric` requires `labels` and they are missing or have length
/// `!= n_nodes`.
pub fn null_distribution(
    n_nodes: usize,
    edges: &[(usize, usize)],
    labels: Option<&[usize]>,
    metric: NullMetric,
    n_samples: usize,
    n_swaps: Option<usize>,
    seed: u64,
) -> Result<NullDistributionResult, SynthGraphError> {
    check_size("n_nodes", n_nodes)?;
    if n_samples == 0 {
        return Err(SynthGraphError::InvalidParameter(
            "n_samples must be >= 1, got 0".to_owned(),
        ));
    }
    if n_samples > MAX_NULL_BATCH_EDGES {
        return Err(SynthGraphError::InvalidParameter(format!(
            "n_samples ({n_samples}) exceeds MAX_NULL_BATCH_EDGES ({MAX_NULL_BATCH_EDGES})"
        )));
    }
    if metric.requires_labels() {
        match labels {
            None => {
                return Err(SynthGraphError::InvalidParameter(
                    "this metric requires node labels".to_owned(),
                ));
            }
            Some(l) if l.len() != n_nodes => {
                return Err(SynthGraphError::InvalidParameter(format!(
                    "labels length ({}) does not match n_nodes ({n_nodes})",
                    l.len()
                )));
            }
            Some(_) => {}
        }
    }

    let canonical = validate_simple_undirected(n_nodes, edges)?;
    let swaps = swap_attempts(n_swaps, canonical.len())?;
    let observed = metric.evaluate(n_nodes, &canonical, labels)?;

    let stop = stop::flag();
    let samples: Vec<Option<f64>> = (0..n_samples)
        .into_par_iter()
        .map(|replica| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            rng.set_stream(replica as u64);
            let rewired = maslov_sneppen_mix(&canonical, swaps, &mut rng, &stop)?;
            metric.evaluate(n_nodes, &rewired, labels)
        })
        .collect::<Result<_, _>>()?;

    Ok(summarise_null_samples(observed, samples))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unwrap keeps test assertions terse")]
mod tests {
    use super::*;

    fn degree_seq(n_nodes: usize, edges: &[(usize, usize)]) -> Vec<usize> {
        let mut deg = vec![0usize; n_nodes];
        for &(u, v) in edges {
            deg[u] += 1;
            deg[v] += 1;
        }
        deg
    }

    #[test]
    fn erdos_gallai_accepts_graphical_and_rejects_non_graphical() {
        assert!(is_graphical(&[]));
        assert!(is_graphical(&[0, 0, 0]));
        assert!(is_graphical(&[2, 2, 2]));
        assert!(is_graphical(&[3, 3, 2, 2, 2]));
        assert!(!is_graphical(&[1, 1, 1])); // odd sum
        assert!(!is_graphical(&[3, 3, 1, 1])); // Erdős–Gallai violation
        assert!(!is_graphical(&[4, 2, 2, 0])); // d_max >= n
    }

    #[test]
    fn configuration_model_realises_exact_degrees_and_is_simple() {
        let degrees = [4, 3, 3, 2, 2, 2, 1, 1, 0];
        let edges = configuration_model_simple(&degrees, None, Some(42)).unwrap();
        assert_eq!(degree_seq(degrees.len(), &edges), degrees);
        // Simple & canonical: u < v, strictly increasing.
        for &(u, v) in &edges {
            assert!(u < v);
        }
        assert!(edges.windows(2).all(|w| w[0] < w[1]));

        // Non-graphical refused.
        assert!(configuration_model_simple(&[3, 3, 1, 1], None, Some(1)).is_err());
    }

    #[test]
    fn havel_hakimi_picks_highest_degree_then_lowest_id() {
        // Ties everywhere: any other pick order changes these edges.
        let edges = havel_hakimi(&[3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 0]).unwrap();
        let expected = [
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 2),
            (1, 3),
            (2, 7),
            (3, 7),
            (4, 5),
            (4, 6),
            (5, 6),
            (8, 9),
        ];
        assert_eq!(edges, expected);
    }

    #[test]
    fn rewire_preserves_exact_degrees_and_is_deterministic() {
        let sbm = crate::generate_sbm_core(60, 3, 0.25, 0.02, None, Some(7)).unwrap();
        let edges: Vec<(usize, usize)> = sbm
            .canonical_edges
            .iter()
            .map(|&(u, v)| (usize::try_from(u).unwrap(), usize::try_from(v).unwrap()))
            .collect();
        let orig_deg = degree_seq(60, &edges);

        let r1 = rewire_degree_preserving(60, &edges, None, Some(99)).unwrap();
        let r2 = rewire_degree_preserving(60, &edges, None, Some(99)).unwrap();
        assert_eq!(r1, r2);
        assert_eq!(degree_seq(60, &r1), orig_deg);
        assert_ne!(r1, edges, "mixing should move edges");
    }

    #[test]
    fn null_distribution_detects_strong_community_homophily_and_handles_zero_std() {
        let sbm = crate::generate_sbm_core(80, 2, 0.3, 0.01, None, Some(13)).unwrap();
        let edges: Vec<(usize, usize)> = sbm
            .canonical_edges
            .iter()
            .map(|&(u, v)| (usize::try_from(u).unwrap(), usize::try_from(v).unwrap()))
            .collect();

        let res = null_distribution(
            80,
            &edges,
            Some(&sbm.labels),
            NullMetric::AdjustedHomophily,
            64,
            None,
            42,
        )
        .unwrap();
        assert_eq!(res.n_valid, 64);
        assert!(res.observed.unwrap() > 0.7);
        assert!(res.mean.unwrap().abs() < 0.15);
        assert!(res.z_score.unwrap() > 5.0);
        assert!(res.p_greater.unwrap() < 0.05);

        // Rigid triangle K_3: all rewirings are identical -> std == 0 -> z_score is None.
        let tri = [(0, 1), (0, 2), (1, 2)];
        let rigid = null_distribution(3, &tri, None, NullMetric::Clustering, 10, None, 1).unwrap();
        assert_eq!(rigid.observed, Some(1.0));
        assert_eq!(rigid.std, Some(0.0));
        assert_eq!(rigid.z_score, None);
    }

    #[test]
    fn null_models_reject_huge_n_samples_and_filter_non_finite_z_score() {
        let huge = MAX_NULL_BATCH_EDGES + 1;
        assert!(rewire_degree_preserving_batch_with_offset(3, &[], huge, None, 1, 0).is_err());
        assert!(null_distribution(3, &[], None, NullMetric::Clustering, huge, None, 1).is_err());

        // Extreme std near f64::MIN_POSITIVE where (obs - mean) / std overflows to infinity.
        let summary = summarise_null_samples(
            Some(1e308),
            vec![Some(0.0), Some(1e-308), Some(0.0), Some(1e-308)],
        );
        assert_eq!(summary.z_score, None);
    }

    #[test]
    fn n_swaps_has_a_ceiling_that_grows_with_the_graph() {
        assert_eq!(swap_attempts(None, 7).unwrap(), 70);
        assert_eq!(swap_attempts(Some(MAX_SWAPS), 1).unwrap(), MAX_SWAPS);
        assert!(swap_attempts(Some(MAX_SWAPS + 1), 100_000).is_err());
        assert!(swap_attempts(Some(MAX_SWAPS + 1), 100_001).is_ok());
        assert!(swap_attempts(Some(usize::MAX), 100_001).is_err());
    }

    #[test]
    fn a_raised_stop_flag_ends_every_null_model() {
        let edges = [(0, 1), (2, 3)];
        stop::set(std::sync::Arc::new(AtomicBool::new(true)));
        let model = configuration_model_simple(&[1; 4], None, Some(1));
        let rewired = rewire_degree_preserving(4, &edges, None, Some(1));
        let batch = rewire_degree_preserving_batch(4, &edges, 2, None, 1);
        let null = null_distribution(4, &edges, None, NullMetric::Assortativity, 2, None, 1);
        stop::set(std::sync::Arc::default());

        for stopped in [
            model.is_err(),
            rewired.is_err(),
            batch.is_err(),
            null.is_err(),
        ] {
            assert!(stopped);
        }
        assert!(rewire_degree_preserving(4, &edges, None, Some(1)).is_ok());
    }
}
