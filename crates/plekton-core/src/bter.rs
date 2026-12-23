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
//! 2. **Phase 2 (excess-degree Chung–Lu)**: every node receives residual weight
//!    `w_u = max(0, d_u - E[d_u^(1)])` (degree-1 nodes keep `w_u = 1`), and
//!    `round(0.5 * sum w_u)` inter-block edges are sampled proportional to
//!    `w_u * w_v`, discarding self-loops and duplicates.

use std::collections::{BTreeMap, HashSet};

use plekton_metrics::count_to_f64;
use rand::Rng;
use rand_distr::{Distribution, Geometric};

use crate::{
    sampling::{check_size, decode_upper_tri, seeded_rng},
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
///   to `0.0` (pure Phase 2 Chung–Lu).
/// * `seed`: deterministic `ChaCha8Rng` seed (`None` draws from OS entropy).
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] on duplicate degrees,
/// out-of-range clustering values, `degree < 2` in `clustering_by_degree`, or
/// excessive projected edge count, and [`SynthGraphError::GenerationFailed`] if
/// the generated edge count exceeds [`MAX_BTER_EDGES`].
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

    let mut rng = seeded_rng(seed);
    let mut raw_edges: Vec<(usize, usize)> = Vec::new();
    let mut excess = vec![0.0_f64; n_nodes];

    // Degree-1 nodes skip Phase 1 and keep full residual weight 1.0 for Phase 2.
    let mut first_d2 = n_nodes;
    for (u, &d) in target_degrees.iter().enumerate() {
        if d == 1 {
            excess[u] = 1.0;
        } else if d >= 2 {
            first_d2 = u;
            break;
        }
    }

    // Phase 1: partition nodes with d >= 2 into affinity blocks of size d_min + 1.
    let mut pos = first_d2;
    while pos < n_nodes {
        let d_min = target_degrees[pos];
        let remaining = n_nodes - pos;
        let block_size = d_min.saturating_add(1).min(remaining);
        let block_end = pos + block_size;
        if block_size >= 2 {
            let target_cc = cc_map.get(&d_min).copied().unwrap_or(0.0);
            let rho = target_cc.cbrt().clamp(0.0, 1.0);
            sample_er_block(pos, block_size, rho, &mut rng, &mut raw_edges)?;
            let expected_internal = rho * count_to_f64(block_size - 1);
            for u in pos..block_end {
                excess[u] = (count_to_f64(target_degrees[u]) - expected_internal).max(0.0);
            }
        } else {
            excess[pos] = count_to_f64(target_degrees[pos]);
        }
        pos = block_end;
    }

    // Phase 2: Chung–Lu excess-degree sampling.
    let mut active_nodes = Vec::new();
    let mut cdf = Vec::new();
    let mut total_excess = 0.0_f64;
    for (u, &w) in excess.iter().enumerate() {
        if w > 0.0 {
            total_excess += w;
            active_nodes.push(u);
            cdf.push(total_excess);
        }
    }

    if active_nodes.len() >= 2 && total_excess > 0.0 {
        for v in &mut cdf {
            *v /= total_excess;
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }
        let e2_f64 = (0.5 * total_excess).round();
        if !e2_f64.is_finite() || e2_f64 > count_to_f64(MAX_BTER_EDGES) {
            return Err(SynthGraphError::InvalidParameter(format!(
                "projected Phase 2 edge count ({e2_f64:.0}) exceeds MAX_BTER_EDGES ({MAX_BTER_EDGES})"
            )));
        }
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "e2_f64 is checked finite, non-negative, and <= MAX_BTER_EDGES"
        )]
        let e2 = e2_f64 as usize;
        let to_reserve = e2.min(MAX_BTER_EDGES.saturating_sub(raw_edges.len()));
        raw_edges.try_reserve(to_reserve).map_err(|_| {
            SynthGraphError::GenerationFailed(format!("cannot allocate {to_reserve} BTER edges"))
        })?;
        let last_idx = active_nodes.len() - 1;
        for _ in 0..e2 {
            let u1: f64 = rng.gen();
            let u2: f64 = rng.gen();
            let a = active_nodes[cdf.partition_point(|&x| x < u1).min(last_idx)];
            let b = active_nodes[cdf.partition_point(|&x| x < u2).min(last_idx)];
            if a != b {
                raw_edges.push(plekton_kernels::canonical::canon_edge(a, b));
                if raw_edges.len() > MAX_BTER_EDGES {
                    return Err(SynthGraphError::GenerationFailed(format!(
                        "BTER edge count exceeded MAX_BTER_EDGES ({MAX_BTER_EDGES})"
                    )));
                }
            }
        }
    }

    raw_edges.sort_unstable();
    raw_edges.dedup();
    Ok(BterResult {
        n_nodes,
        edges: raw_edges,
    })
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
    }
}
