// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Affiliation Graph Model (AGM / BIGCLAM) overlapping-community generator in pure Rust.
//!
//! Implements the exact non-negative affiliation model of J. Yang and J. Leskovec,
//! *"Overlapping community detection at scale: a nonnegative matrix factorization
//! approach"*, *WSDM* 2013 (`doi:10.1145/2433396.2433471`):
//!
//! Each pair of distinct nodes `(u, v)` connects independently with probability
//! `P((u, v) in E) = 1 - (1 - epsilon) * exp(-F_u · F_v)` where `F_{uc} >= 0` is
//! node `u`'s affiliation strength to community `c` and `epsilon in [0, 1)` is an
//! optional background edge probability.
//!
//! Sampling exploits the exact union identity
//! `1 - (1 - epsilon) * prod_c exp(-F_{uc} F_{vc})`: edges are sampled sparsely
//! within each community's active member list (using geometric skip rejection
//! sampling when sparse) plus an `O(E_bg log N)` background pass, then sorted
//! and deduplicated.

use std::collections::HashSet;

use plekton_metrics::count_to_f64;
use rand::Rng;
use rand_distr::{Distribution, Geometric};

use crate::{
    sampling::{check_size, decode_upper_tri, seeded_rng},
    SynthGraphError,
};

/// Upper bound on total AGM edges to protect against runaway allocation.
pub const MAX_AGM_EDGES: usize = 50_000_000;

/// Output of [`generate_agm_core`] and [`generate_overlapping_sbm_core`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgmResult {
    /// Number of nodes `N`.
    pub n_nodes: usize,
    /// Canonical sorted simple undirected edges `(u, v)` with `u < v`.
    pub edges: Vec<(usize, usize)>,
    /// Dominant community label per node (`argmax_c F_{uc}`), or `None` if any
    /// node has zero positive affiliations.
    pub dominant_labels: Option<Vec<usize>>,
    /// Per-node sorted list of communities with positive affiliation strength.
    pub memberships: Vec<Vec<usize>>,
}

/// Generate a simple undirected AGM / BIGCLAM graph from per-community affiliation lists.
///
/// * `n_nodes`: total number of nodes.
/// * `community_members`: slice of `K` communities; entry `c` holds `(node, strength)`
///   pairs with `node < n_nodes`, unique per community, and finite `strength >= 0.0`.
/// * `background_prob`: optional uniform background edge probability `epsilon in [0, 1)`.
/// * `seed`: deterministic `ChaCha8Rng` seed (`None` draws from OS entropy).
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] on out-of-range node IDs,
/// duplicate members within a community, invalid strengths or `background_prob`,
/// and [`SynthGraphError::GenerationFailed`] if edge count exceeds [`MAX_AGM_EDGES`].
pub fn generate_agm_core(
    n_nodes: usize,
    community_members: &[Vec<(usize, f64)>],
    background_prob: f64,
    seed: Option<u64>,
) -> Result<AgmResult, SynthGraphError> {
    check_size("n_nodes", n_nodes)?;
    if !background_prob.is_finite() || !(0.0..1.0).contains(&background_prob) {
        return Err(SynthGraphError::InvalidParameter(format!(
            "background_prob must be finite and in [0, 1), got {background_prob}"
        )));
    }

    let mut active_comms: Vec<Vec<(usize, f64)>> = Vec::with_capacity(community_members.len());
    let mut best_strength = vec![0.0_f64; n_nodes];
    let mut best_comm = vec![0usize; n_nodes];
    let mut memberships: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];

    for (c, members) in community_members.iter().enumerate() {
        let mut visited = HashSet::with_capacity(members.len());
        let mut clean = Vec::with_capacity(members.len());
        for &(u, strength) in members {
            if u >= n_nodes {
                return Err(SynthGraphError::InvalidParameter(format!(
                    "community {c} references node {u} outside 0..{n_nodes}"
                )));
            }
            if !strength.is_finite() || strength < 0.0 {
                return Err(SynthGraphError::InvalidParameter(format!(
                    "affiliation strength must be finite and >= 0, got {strength}"
                )));
            }
            if !visited.insert(u) {
                return Err(SynthGraphError::InvalidParameter(format!(
                    "duplicate node {u} in community {c}"
                )));
            }
            if strength > 0.0 {
                clean.push((u, strength));
                memberships[u].push(c);
                if strength > best_strength[u] {
                    best_strength[u] = strength;
                    best_comm[u] = c;
                }
            }
        }
        clean.sort_unstable_by_key(|&(u, _)| u);
        active_comms.push(clean);
    }

    let mut rng = seeded_rng(seed);
    let mut edges: Vec<(usize, usize)> = Vec::new();

    for comm in &active_comms {
        sample_community_edges(comm, &mut rng, &mut edges)?;
    }
    if background_prob > 0.0 && n_nodes >= 2 {
        sample_background_edges(n_nodes, background_prob, &mut rng, &mut edges)?;
    }

    edges.sort_unstable();
    edges.dedup();

    let dominant_labels = if n_nodes > 0 && best_strength.iter().all(|&s| s > 0.0) {
        Some(best_comm)
    } else {
        None
    };

    Ok(AgmResult {
        n_nodes,
        edges,
        dominant_labels,
        memberships,
    })
}

/// Generate a synthetic overlapping-community graph via the AGM / BIGCLAM model.
///
/// Assigns nodes to `n_communities` overlapping communities with expected
/// membership count `avg_memberships in (0, n_communities]` and uniform positive
/// `affiliation_strength`, then samples edges via [`generate_agm_core`].
/// Drawing the memberships takes `O(n_nodes * n_communities)` time when
/// `avg_memberships > 1`.
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] on invalid counts, rates, or
/// strengths, or propagates errors from [`generate_agm_core`].
pub fn generate_overlapping_sbm_core(
    n_nodes: usize,
    n_communities: usize,
    avg_memberships: f64,
    affiliation_strength: f64,
    background_prob: f64,
    seed: Option<u64>,
) -> Result<AgmResult, SynthGraphError> {
    check_size("n_nodes", n_nodes)?;
    if n_nodes < 2 {
        return Err(SynthGraphError::InvalidParameter(format!(
            "n_nodes must be >= 2 for overlapping SBM, got {n_nodes}"
        )));
    }
    if n_communities == 0 || n_communities > n_nodes {
        return Err(SynthGraphError::InvalidParameter(format!(
            "n_communities must be in 1..={n_nodes}, got {n_communities}"
        )));
    }
    let max_m = count_to_f64(n_communities);
    if !avg_memberships.is_finite() || avg_memberships <= 0.0 || avg_memberships > max_m {
        return Err(SynthGraphError::InvalidParameter(format!(
            "avg_memberships must be finite and in (0, n_communities = {max_m}], got {avg_memberships}"
        )));
    }
    if !affiliation_strength.is_finite() || affiliation_strength <= 0.0 {
        return Err(SynthGraphError::InvalidParameter(format!(
            "affiliation_strength must be finite and > 0, got {affiliation_strength}"
        )));
    }
    if !background_prob.is_finite() || !(0.0..1.0).contains(&background_prob) {
        return Err(SynthGraphError::InvalidParameter(format!(
            "background_prob must be finite and in [0, 1), got {background_prob}"
        )));
    }

    let mut rng = seeded_rng(seed);
    let mut comms: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_communities];

    let base_size = n_nodes / n_communities;
    let rem = n_nodes % n_communities;
    let mut base_comm = vec![0usize; n_nodes];
    let mut node = 0usize;
    for c in 0..n_communities {
        let size = base_size + usize::from(c < rem);
        for _ in 0..size {
            base_comm[node] = c;
            node += 1;
        }
    }

    if avg_memberships < 1.0 {
        for (u, &bc) in base_comm.iter().enumerate() {
            if rng.gen::<f64>() < avg_memberships {
                comms[bc].push((u, affiliation_strength));
            }
        }
    } else {
        let p_extra = if n_communities > 1 {
            ((avg_memberships - 1.0) / count_to_f64(n_communities - 1)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        for (u, &bc) in base_comm.iter().enumerate() {
            comms[bc].push((u, affiliation_strength));
            if p_extra > 0.0 {
                for (c, members) in comms.iter_mut().enumerate() {
                    if c != bc && rng.gen::<f64>() < p_extra {
                        members.push((u, affiliation_strength));
                    }
                }
            }
        }
    }

    // Derive deterministic stream 1 for edge sampling from the same seed so
    // membership draws and edge draws stay decoupled and reproducible.
    let edge_seed = rng.gen::<u64>();
    generate_agm_core(n_nodes, &comms, background_prob, Some(edge_seed))
}

/// Probability `1 - exp(-fu * fv)` that two affiliation strengths join their nodes.
#[inline]
pub fn agm_pair_prob(fu: f64, fv: f64) -> f64 {
    let prod = fu * fv;
    if prod <= 0.0 {
        0.0
    } else if !prod.is_finite() || prod >= 700.0 {
        1.0
    } else {
        -(-prod).exp_m1()
    }
}

fn push_agm_edge(
    u: usize,
    v: usize,
    edges: &mut Vec<(usize, usize)>,
) -> Result<(), SynthGraphError> {
    edges.push(plekton_kernels::canonical::canon_edge(u, v));
    if edges.len() > MAX_AGM_EDGES {
        return Err(SynthGraphError::GenerationFailed(format!(
            "edge count exceeded the limit of {MAX_AGM_EDGES}"
        )));
    }
    Ok(())
}

fn sample_agm_intra_slice(
    members: &[(usize, f64)],
    max_f: f64,
    rng: &mut impl Rng,
    edges: &mut Vec<(usize, usize)>,
) -> Result<(), SynthGraphError> {
    let n_members = members.len();
    if n_members < 2 {
        return Ok(());
    }
    let p_max = agm_pair_prob(max_f, max_f);
    if p_max <= 0.0 {
        return Ok(());
    }
    if n_members <= 32 || p_max >= 0.5 {
        for i in 0..n_members {
            let (node_u, fu) = members[i];
            for &(node_v, fv) in &members[(i + 1)..n_members] {
                if rng.gen::<f64>() < agm_pair_prob(fu, fv) {
                    push_agm_edge(node_u, node_v, edges)?;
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
    let total = (n_members as u64) * (n_members as u64 - 1) / 2;
    let mut idx = geom.sample(rng);
    while idx < total {
        let Some((row, col)) = decode_upper_tri(idx, n_members) else {
            break;
        };
        let (node_u, fu) = members[row];
        let (node_v, fv) = members[col];
        let p_actual = agm_pair_prob(fu, fv);
        if rng.gen::<f64>() * p_max < p_actual {
            push_agm_edge(node_u, node_v, edges)?;
        }
        let step = geom.sample(rng);
        match idx.checked_add(1).and_then(|val| val.checked_add(step)) {
            Some(next) => idx = next,
            None => break,
        }
    }
    Ok(())
}

fn sample_agm_inter_slices(
    a: &[(usize, f64)],
    max_a: f64,
    b: &[(usize, f64)],
    max_b: f64,
    rng: &mut impl Rng,
    edges: &mut Vec<(usize, usize)>,
) -> Result<(), SynthGraphError> {
    let (na, nb) = (a.len(), b.len());
    if na == 0 || nb == 0 {
        return Ok(());
    }
    let p_max = agm_pair_prob(max_a, max_b);
    if p_max <= 0.0 {
        return Ok(());
    }
    if na.saturating_mul(nb) <= 64 || p_max >= 0.5 {
        for &(u, fu) in a {
            for &(v, fv) in b {
                if rng.gen::<f64>() < agm_pair_prob(fu, fv) {
                    push_agm_edge(u, v, edges)?;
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
        let (u, fu) = a[ia];
        let (v, fv) = b[ib];
        let p_actual = agm_pair_prob(fu, fv);
        if rng.gen::<f64>() * p_max < p_actual {
            push_agm_edge(u, v, edges)?;
        }
        let step = geom.sample(rng);
        match idx.checked_add(1).and_then(|val| val.checked_add(step)) {
            Some(next) => idx = next,
            None => break,
        }
    }
    Ok(())
}

/// Joins every pair of `members` independently with [`agm_pair_prob`] of their strengths.
///
/// Also draws Phase 2 of BTER.
pub fn sample_community_edges(
    members: &[(usize, f64)],
    rng: &mut impl Rng,
    edges: &mut Vec<(usize, usize)>,
) -> Result<(), SynthGraphError> {
    let n_members = members.len();
    if n_members < 2 {
        return Ok(());
    }
    let (min_f, max_f) = members
        .iter()
        .fold((f64::INFINITY, 0.0_f64), |(lo, hi), &(_, f)| {
            (lo.min(f), hi.max(f))
        });
    if max_f <= 0.0 {
        return Ok(());
    }
    // Fast path for uniform strengths (or tiny communities): exact same path and
    // RNG order as overlapping SBM.
    if n_members <= 64 || (max_f - min_f).abs() <= f64::EPSILON * max_f {
        return sample_agm_intra_slice(members, max_f, rng, edges);
    }

    // Heterogeneous strengths: dyadic [2^r, 2^(r+1)) buckets keep rejection
    // acceptance >= 1/4 per bucket pair and prevent O(|C|^2) blowups when a few
    // core nodes have high strength beside many peripheral nodes.
    let mut buckets_map: std::collections::BTreeMap<i32, Vec<(usize, f64)>> =
        std::collections::BTreeMap::new();
    for &(u, f) in members {
        #[allow(
            clippy::cast_possible_truncation,
            reason = "f64 base-2 exponent lies in [-1074, 1023], well within i32"
        )]
        let exp = f.log2().floor() as i32;
        buckets_map.entry(exp).or_default().push((u, f));
    }
    let buckets: Vec<(Vec<(usize, f64)>, f64)> = buckets_map
        .into_values()
        .map(|group| {
            let bmax = group.iter().map(|&(_, f)| f).fold(0.0_f64, f64::max);
            (group, bmax)
        })
        .collect();
    for (i, (ga, ma)) in buckets.iter().enumerate() {
        sample_agm_intra_slice(ga, *ma, rng, edges)?;
        for (gb, mb) in &buckets[(i + 1)..] {
            sample_agm_inter_slices(ga, *ma, gb, *mb, rng, edges)?;
        }
    }
    Ok(())
}

fn sample_background_edges(
    n_nodes: usize,
    prob: f64,
    rng: &mut impl Rng,
    edges: &mut Vec<(usize, usize)>,
) -> Result<(), SynthGraphError> {
    if prob <= 0.0 || (1.0 - prob).to_bits() == 1.0_f64.to_bits() {
        return Ok(());
    }
    let Ok(geom) = Geometric::new(prob) else {
        return Ok(());
    };
    let total = (n_nodes as u64) * (n_nodes as u64 - 1) / 2;
    let mut idx = geom.sample(rng);
    while idx < total {
        let Some((u, v)) = decode_upper_tri(idx, n_nodes) else {
            break;
        };
        edges.push((u, v));
        if edges.len() > MAX_AGM_EDGES {
            return Err(SynthGraphError::GenerationFailed(format!(
                "AGM edge count exceeded MAX_AGM_EDGES ({MAX_AGM_EDGES})"
            )));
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
    use super::*;

    #[test]
    fn agm_exact_overlap_probability_and_determinism() {
        // Two overlapping communities of size 2; nodes 0 and 1 share BOTH communities
        // with strength f0 = 0.6 and f1 = 0.8 => p_exact = 1 - exp(-(0.36 + 0.64)) = 1 - e^-1.
        let comms = vec![vec![(0, 0.6), (1, 0.6)], vec![(0, 0.8), (1, 0.8)]];
        let p_theo = 1.0 - (-1.0_f64).exp();
        let trials = 4000usize;
        let mut hits = 0usize;
        for s in 0..trials {
            let res = generate_agm_core(2, &comms, 0.0, Some(s as u64)).unwrap();
            if res.edges.len() == 1 {
                hits += 1;
            }
        }
        let p_emp = count_to_f64(hits) / count_to_f64(trials);
        assert!(
            (p_emp - p_theo).abs() < 0.025,
            "AGM empirical p={p_emp} drifted from exact 1 - e^-1 = {p_theo}"
        );

        let a = generate_overlapping_sbm_core(60, 4, 2.0, 0.7, 0.01, Some(13)).unwrap();
        let b = generate_overlapping_sbm_core(60, 4, 2.0, 0.7, 0.01, Some(13)).unwrap();
        assert_eq!(a, b);
        assert!(a.dominant_labels.is_some());
        let mean_m = count_to_f64(a.memberships.iter().map(Vec::len).sum()) / 60.0;
        assert!(
            (1.6..=2.4).contains(&mean_m),
            "expected mean memberships near 2.0, got {mean_m}"
        );
    }

    #[test]
    fn agm_unaffiliated_node_yields_none_dominant_labels() {
        let comms = vec![vec![(0, 1.0), (1, 1.0)]];
        let res = generate_agm_core(3, &comms, 0.0, Some(1)).unwrap();
        assert!(res.dominant_labels.is_none());
        assert_eq!(res.memberships[2], [] as [usize; 0]);
    }

    #[test]
    fn agm_dyadic_bucketing_matches_exact_rate_under_heterogeneous_strengths() {
        // 100 members: 1 hub with f=10.0 and 99 members with f=0.05.
        // Without dyadic bucketing, p_max = 1 - exp(-100) ≈ 1 forces O(|C|^2) scan;
        // dyadic bucketing must stay fast and match exact expected edge count.
        let mut comm = vec![(0, 10.0)];
        for u in 1..100 {
            comm.push((u, 0.05));
        }
        let p_hub_leaf = 1.0 - (-10.0_f64 * 0.05).exp();
        let p_leaf_leaf = 1.0 - (-0.05_f64 * 0.05).exp();
        let expected_edges = (99.0_f64 * 98.0 / 2.0).mul_add(p_leaf_leaf, 99.0 * p_hub_leaf);

        let trials = 40usize;
        let mut total = 0usize;
        for seed in 0..trials {
            let res = generate_agm_core(100, std::slice::from_ref(&comm), 0.0, Some(seed as u64))
                .unwrap();
            total += res.edges.len();
        }
        let empirical = count_to_f64(total) / count_to_f64(trials);
        assert!(
            ((empirical - expected_edges) / expected_edges).abs() < 0.12,
            "empirical={empirical}, expected={expected_edges}"
        );
    }
}
