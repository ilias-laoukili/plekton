// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! BTER (Block Two-Level Erdős–Rényi) synthetic graph generator in pure Rust.
//!
//! Implements the two-phase model of C. Seshadhri, T. G. Kolda, and A. Pinar,
//! *"Community structure and scale-free collections of Erdős–Rényi graphs"*,
//! *Physical Review E* 85, 056109 (2012), `doi:10.1103/PhysRevE.85.056109`:
//!
//! 1. **Phase 1 (affinity blocks)**: nodes with target degree `d >= 2` are
//!    grouped into contiguous homogeneous blocks of size `d_min + 1`, and
//!    within-block edges are drawn via geometric skip sampling with probability
//!    `rho_k = c_k^(1/3)` to match the target clustering coefficient `c_k`.
//! 2. **Phase 2 (excess degree)**: every node keeps the residual degree
//!    `w_u = max(0, d_u - E[d_u^(1)])` (degree-1 nodes keep `w_u = 1`). Each pair
//!    joins independently with probability `1 - exp(-theta_u * theta_v)`, where the
//!    weights `theta` are solved so that the expected number of *new* edges of `u`,
//!    pairs already joined in Phase 1 excluded, equals `w_u`. Drawing Chung–Lu
//!    pairs and discarding duplicates instead costs hubs up to 60 % of their degree.

use std::{
    collections::{BTreeMap, HashSet},
    ops::Range,
};

use plekton_metrics::{count_to_f64, stop};
use rand::Rng;
use rand_distr::{Distribution, Geometric};

use crate::{
    agm::{agm_pair_prob, sample_community_edges},
    null_models::is_graphical,
    sampling::{check_size, check_stop, decode_upper_tri, seeded_rng},
    SynthGraphError,
};

/// Upper bound on total BTER edges to protect against runaway allocation.
pub const MAX_BTER_EDGES: usize = 50_000_000;

/// Output of [`generate_bter_core`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BterResult {
    /// Total number of nodes (sum of supplied `degree_counts`).
    pub n_nodes: usize,
    /// Canonical sorted simple undirected edges `(u, v)` with `u < v`.
    pub edges: Vec<(usize, usize)>,
}

/// Generate a simple undirected BTER graph matching `degree_counts` and
/// `clustering_by_degree`.
///
/// * `degree_counts`: `(degree, count)` pairs with unique degrees; total
///   `n_nodes = sum(count)`.
/// * `clustering_by_degree`: `(degree, target_cc)` pairs for `degree >= 2` with
///   `target_cc` finite and in `[0, 1]`. Degrees absent from this map default
///   to `0.0` (Phase 2 only).
/// * `seed`: deterministic `ChaCha8Rng` seed (`None` draws from OS entropy).
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] on duplicate degrees, degrees that no
/// simple graph can have (an odd sum is accepted), out-of-range clustering values, `degree < 2` in
/// `clustering_by_degree`, or excessive projected edge count, and
/// [`SynthGraphError::GenerationFailed`] if the generated edge count exceeds
/// [`MAX_BTER_EDGES`].
pub fn generate_bter_core(
    degree_counts: &[(usize, usize)],
    clustering_by_degree: &[(usize, f64)],
    seed: Option<u64>,
) -> Result<BterResult, SynthGraphError> {
    let (deg_map, cc_map, n_nodes) = validate_bter_inputs(degree_counts, clustering_by_degree)?;
    check_size("n_nodes", n_nodes)?;
    if n_nodes == 0 {
        return Ok(BterResult {
            n_nodes: 0,
            edges: Vec::new(),
        });
    }

    // Build target degree sequence sorted ascending: d=0, d=1, then d>=2.
    let mut target_degrees = Vec::with_capacity(n_nodes);
    for (&deg, &cnt) in &deg_map {
        target_degrees.resize(target_degrees.len() + cnt, deg);
    }

    let total_degree: usize = target_degrees.iter().sum();
    // Degrees are met on average, so an odd sum is fine: one more node of degree 1 evens it.
    target_degrees.resize(n_nodes + total_degree % 2, 1);
    let possible = is_graphical(&target_degrees);
    target_degrees.truncate(n_nodes);
    if !possible {
        return Err(SynthGraphError::InvalidParameter(
            "degree_counts: no simple graph has these degrees; lower the largest degrees or add \
             nodes"
                .to_owned(),
        ));
    }

    let mut rng = seeded_rng(seed);
    let target_edges = total_degree / 2;
    let mut raw_edges: Vec<(usize, usize)> = Vec::new();
    raw_edges.try_reserve(target_edges).map_err(|_| {
        SynthGraphError::GenerationFailed(format!("cannot allocate {target_edges} BTER edges"))
    })?;
    let mut classes: Vec<ExcessClass> = Vec::new();

    // Degree-1 nodes skip Phase 1 and keep their whole degree for Phase 2.
    let first_d1 = target_degrees.partition_point(|&d| d == 0);
    let first_d2 = target_degrees.partition_point(|&d| d < 2);
    if first_d1 < first_d2 {
        classes.push(ExcessClass {
            nodes: first_d1..first_d2,
            block: 0..0,
            rho: 0.0,
            excess: 1.0,
        });
    }

    // Phase 1: partition nodes with d >= 2 into affinity blocks of size d_min + 1.
    let mut pos = first_d2;
    while pos < n_nodes {
        let d_min = target_degrees[pos];
        let block = pos..pos + d_min.saturating_add(1).min(n_nodes - pos);
        let target_cc = cc_map.get(&d_min).copied().unwrap_or(0.0);
        let rho = target_cc.cbrt().clamp(0.0, 1.0);
        sample_er_block(pos, block.len(), rho, &mut rng, &mut raw_edges)?;
        let expected_internal = rho * count_to_f64(block.len() - 1);
        for run in target_degrees[block.clone()].chunk_by(|a, b| a == b) {
            let nodes = pos..pos + run.len();
            pos = nodes.end;
            let excess = count_to_f64(run[0]) - expected_internal;
            if excess <= 0.0 {
                continue;
            }
            match classes.last_mut() {
                // Only a full block of one degree is this long, so the last class holds
                // blocks identical to this one. Equal block sizes alone would not prove it.
                Some(last) if run.len() == run[0] + 1 && last.block.len() == run.len() => {
                    last.nodes.end = nodes.end;
                }
                _ => classes.push(ExcessClass {
                    nodes,
                    block: block.clone(),
                    rho,
                    excess,
                }),
            }
        }
    }

    // Phase 2: one AGM community whose strengths are the solved weights.
    let members: Vec<(usize, f64)> = classes
        .iter()
        .zip(solve_weights(&classes)?)
        .flat_map(|(class, weight)| class.nodes.clone().map(move |u| (u, weight)))
        .collect();
    // In a buffer of its own: Phase 2 draws again pairs that Phase 1 joined, and counting those
    // twice would refuse dense graphs that respect the limit.
    let mut phase_2 = Vec::new();
    sample_community_edges(&members, &mut rng, &mut phase_2)?;
    raw_edges.append(&mut phase_2);

    raw_edges.sort_unstable();
    raw_edges.dedup();
    Ok(BterResult {
        n_nodes,
        edges: raw_edges,
    })
}

/// Consecutive nodes with the same degree and the same kind of affinity block, which
/// Phase 2 treats alike.
struct ExcessClass {
    nodes: Range<usize>,
    /// Their affinity block, or the first one when the class fills several identical blocks.
    block: Range<usize>,
    /// Phase 1 link probability inside `block`.
    rho: f64,
    /// Degree that Phase 1 is expected to leave unmet, always positive.
    excess: f64,
}

impl ExcessClass {
    /// Expected number of nodes of `other` that Phase 1 leaves unlinked from one node of `self`.
    fn unlinked(&self, other: &Self) -> f64 {
        let own = if self.nodes.start == other.nodes.start {
            1.0
        } else {
            0.0
        };
        let others = count_to_f64(other.nodes.len()) - own;
        if self.block.contains(&other.nodes.start) {
            let mates = count_to_f64(other.nodes.len().min(self.block.len())) - own;
            self.rho.mul_add(-mates, others)
        } else {
            others
        }
    }
}

/// Solves the Phase 2 weight of each class: joining every pair with probability
/// `1 - exp(-theta_u * theta_v)` then gives each node its `excess` in new edges on average.
///
/// A pass visits every pair of classes and multiplies each weight by
/// `sqrt(excess / expected)`, which never increases the worst error. Targets that no graph can
/// meet settle on a compromise, so the loop also stops once ten passes cut the worst error by
/// less than 3 %.
fn solve_weights(classes: &[ExcessClass]) -> Result<Vec<f64>, SynthGraphError> {
    let total: f64 = classes
        .iter()
        .map(|class| count_to_f64(class.nodes.len()) * class.excess)
        .sum();
    let mut weights: Vec<f64> = classes
        .iter()
        .map(|class| class.excess / total.sqrt())
        .collect();
    let mut checkpoint = f64::INFINITY;
    let mut pass = 0usize;
    let stop = stop::flag();
    loop {
        check_stop(&stop)?;
        pass += 1;
        let mut expected = vec![0.0_f64; classes.len()];
        for (k, class) in classes.iter().enumerate() {
            for (l, other) in classes[..=k].iter().enumerate() {
                let prob = agm_pair_prob(weights[k], weights[l]);
                expected[k] = class.unlinked(other).mul_add(prob, expected[k]);
                if l < k {
                    expected[l] = other.unlinked(class).mul_add(prob, expected[l]);
                }
            }
        }
        let mut error = 0.0_f64;
        for ((weight, class), degree) in weights.iter_mut().zip(classes).zip(expected) {
            let ratio = class.excess / degree;
            *weight *= ratio.sqrt();
            error = error.max(ratio.ln().abs());
        }
        if error < 1e-3 {
            return Ok(weights);
        }
        if pass.is_multiple_of(10) {
            // `>=`: with nobody left to join, both errors are infinite and the loop must end.
            if error >= 0.97 * checkpoint {
                return Ok(weights);
            }
            checkpoint = error;
        }
    }
}

type ValidatedBterInputs = (BTreeMap<usize, usize>, BTreeMap<usize, f64>, usize);

fn validate_bter_inputs(
    degree_counts: &[(usize, usize)],
    clustering_by_degree: &[(usize, f64)],
) -> Result<ValidatedBterInputs, SynthGraphError> {
    let mut deg_map: BTreeMap<usize, usize> = BTreeMap::new();
    let mut seen_deg: HashSet<usize> = HashSet::with_capacity(degree_counts.len());
    let mut n_nodes = 0usize;
    let mut total_deg = 0u128;

    for &(deg, cnt) in degree_counts {
        if !seen_deg.insert(deg) {
            return Err(SynthGraphError::InvalidParameter(format!(
                "duplicate degree {deg} in degree_counts"
            )));
        }
        if cnt == 0 {
            continue;
        }
        n_nodes = n_nodes.checked_add(cnt).ok_or_else(|| {
            SynthGraphError::InvalidParameter("degree_counts sum overflows usize".to_owned())
        })?;
        total_deg = total_deg.saturating_add((deg as u128) * (cnt as u128));
        deg_map.insert(deg, cnt);
    }

    if n_nodes > 0 {
        if let Some(&max_deg) = deg_map.keys().next_back() {
            if max_deg >= n_nodes {
                return Err(SynthGraphError::InvalidParameter(format!(
                    "target degree {max_deg} must be < n_nodes ({n_nodes})"
                )));
            }
        }
    }

    if total_deg / 2 > MAX_BTER_EDGES as u128 {
        return Err(SynthGraphError::InvalidParameter(format!(
            "projected BTER edge count (~{}) exceeds MAX_BTER_EDGES ({MAX_BTER_EDGES})",
            total_deg / 2
        )));
    }

    let mut cc_map: BTreeMap<usize, f64> = BTreeMap::new();
    let mut seen_cc: HashSet<usize> = HashSet::with_capacity(clustering_by_degree.len());
    for &(deg, cc) in clustering_by_degree {
        if !seen_cc.insert(deg) {
            return Err(SynthGraphError::InvalidParameter(format!(
                "duplicate degree {deg} in clustering_by_degree"
            )));
        }
        if deg < 2 {
            return Err(SynthGraphError::InvalidParameter(format!(
                "clustering_by_degree requires degree >= 2, got {deg}"
            )));
        }
        if !cc.is_finite() || !(0.0..=1.0).contains(&cc) {
            return Err(SynthGraphError::InvalidParameter(format!(
                "clustering coefficient for degree {deg} must be finite and in [0, 1], got {cc}"
            )));
        }
        cc_map.insert(deg, cc);
    }

    Ok((deg_map, cc_map, n_nodes))
}

fn sample_er_block(
    start: usize,
    block_size: usize,
    prob: f64,
    rng: &mut impl Rng,
    edges: &mut Vec<(usize, usize)>,
) -> Result<(), SynthGraphError> {
    if block_size < 2 || prob <= 0.0 {
        return Ok(());
    }
    if prob >= 1.0 {
        for i in 0..block_size {
            for j in (i + 1)..block_size {
                edges.push((start + i, start + j));
                if edges.len() > MAX_BTER_EDGES {
                    return Err(SynthGraphError::GenerationFailed(format!(
                        "BTER edge count exceeded MAX_BTER_EDGES ({MAX_BTER_EDGES})"
                    )));
                }
            }
        }
        return Ok(());
    }
    if (1.0 - prob).to_bits() == 1.0_f64.to_bits() {
        return Ok(());
    }
    let Ok(geom) = Geometric::new(prob) else {
        return Ok(());
    };
    let total = (block_size as u64) * (block_size as u64 - 1) / 2;
    let mut idx = geom.sample(rng);
    while idx < total {
        let Some((r, c)) = decode_upper_tri(idx, block_size) else {
            break;
        };
        edges.push((start + r, start + c));
        if edges.len() > MAX_BTER_EDGES {
            return Err(SynthGraphError::GenerationFailed(format!(
                "BTER edge count exceeded MAX_BTER_EDGES ({MAX_BTER_EDGES})"
            )));
        }
        let step = geom.sample(rng);
        match idx.checked_add(1).and_then(|v| v.checked_add(step)) {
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
    fn bter_reproduces_high_clustering_and_is_deterministic() {
        // 300 nodes with target degree 6 and high clustering 0.65.
        let deg_counts = [(1, 60), (6, 240)];
        let cc_by_deg = [(6, 0.65)];
        let g1 = generate_bter_core(&deg_counts, &cc_by_deg, Some(42)).unwrap();
        let g2 = generate_bter_core(&deg_counts, &cc_by_deg, Some(42)).unwrap();
        assert_eq!(g1, g2);
        assert_eq!(g1.n_nodes, 300);
        assert!(g1.edges.iter().all(|&(u, v)| u < v && v < 300));
        let cc = compute_clustering_coefficient(g1.n_nodes, &g1.edges).unwrap();
        assert!(
            cc > 0.35,
            "BTER should produce strong local clustering, got {cc}"
        );
    }

    #[test]
    fn bter_validation_rejects_bad_inputs() {
        assert!(generate_bter_core(&[(2, 5), (2, 3)], &[], Some(1)).is_err());
        assert!(generate_bter_core(&[(2, 5)], &[(1, 0.5)], Some(1)).is_err());
        assert!(generate_bter_core(&[(2, 5)], &[(2, 1.2)], Some(1)).is_err());
        assert!(generate_bter_core(&[(2, 5)], &[(2, f64::NAN)], Some(1)).is_err());
        // Degree >= n_nodes is impossible in a simple graph and must be refused before allocation.
        assert!(generate_bter_core(&[(5, 5)], &[], Some(1)).is_err());
        assert!(generate_bter_core(&[(1_000_000, 3)], &[], Some(1)).is_err());
        // Twenty hubs of degree 500 among nodes of degree 1: no simple graph. An odd sum is fine.
        assert!(generate_bter_core(&[(1, 980), (500, 20)], &[], Some(1)).is_err());
        assert!(generate_bter_core(&[(1, 3)], &[], Some(1)).is_ok());
    }

    /// Mean degree of each node over 1000 seeds.
    fn mean_degrees(degree_counts: &[(usize, usize)], clustering: &[(usize, f64)]) -> Vec<f64> {
        let mut sums = vec![0usize; degree_counts.iter().map(|&(_, count)| count).sum()];
        for seed in 0..1000 {
            let graph = generate_bter_core(degree_counts, clustering, Some(seed)).unwrap();
            for (u, v) in graph.edges {
                sums[u] += 1;
                sums[v] += 1;
            }
        }
        sums.into_iter()
            .map(|sum| count_to_f64(sum) / 1000.0)
            .collect()
    }

    #[test]
    fn bter_gives_every_node_its_target_degree() {
        // Full (2, 4), mixed (4, 4, 15, 15, 15) and cut-short (five nodes of 15) affinity blocks.
        let deg_counts = [(0, 1), (1, 30), (2, 60), (4, 7), (15, 8)];
        let cc_by_deg = [(2, 0.2), (4, 0.2), (15, 0.3)];
        let targets = deg_counts
            .iter()
            .flat_map(|&(degree, count)| std::iter::repeat_n(degree, count));
        for (node, (mean, target)) in mean_degrees(&deg_counts, &cc_by_deg)
            .into_iter()
            .zip(targets)
            .enumerate()
        {
            assert!(
                (mean - count_to_f64(target)).abs() < 0.4,
                "node {node}: mean degree {mean}, target {target}"
            );
        }
    }

    #[test]
    fn bter_solver_does_not_stop_on_a_flat_pass() {
        // The worst error stays flat for one pass here, then falls again.
        let deg_counts = [(1, 6), (2, 3), (3, 5), (5, 1), (6, 6), (39, 1), (129, 131)];
        let means = mean_degrees(&deg_counts, &[(3, 1.0), (6, 1.0)]);
        let small = means[..6].iter().sum::<f64>() / 6.0;
        assert!((small - 1.0).abs() < 0.1, "degree-1 nodes: {small}");
        // A star, met only in the limit: ending the solver sooner leaves its hub at 91.
        let hub = mean_degrees(&[(1, 99), (99, 1)], &[])[99];
        assert!(hub > 98.0, "hub: {hub}");
    }

    #[test]
    fn a_raised_stop_flag_ends_the_solver() {
        stop::set(std::sync::Arc::new(true.into()));
        let stopped = generate_bter_core(&[(2, 5)], &[], Some(1));
        stop::set(std::sync::Arc::default());
        assert!(matches!(stopped, Err(SynthGraphError::GenerationFailed(_))));
    }

    #[test]
    fn bter_impossible_targets_terminate_and_favour_neither_side() {
        // Complete cliques leave the hub nobody to join.
        let cliques = generate_bter_core(&[(3, 180), (180, 1)], &[(3, 1.0)], Some(1)).unwrap();
        assert_eq!(cliques.edges.len(), 270);
        // A wheel: the clustered rim cannot give its hub 199 links, but gives far more than 50.
        let wheel = generate_bter_core(&[(3, 199), (199, 1)], &[(3, 2.0 / 3.0)], Some(1)).unwrap();
        let hub_degree = wheel.edges.iter().filter(|&&(_, v)| v == 199).count();
        assert!(hub_degree > 90, "hub degree {hub_degree}");
    }
}
