// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! BTER (Block Two-Level Erdős–Rényi) parameter estimation.
//!
//! Measures the empirical degree distribution and exact mean local clustering
//! coefficient per degree required by the BTER generator (C. Seshadhri,
//! T. G. Kolda & A. Pinar, *Phys. Rev. E* 85, 056109, 2012,
//! `doi:10.1103/PhysRevE.85.056109`).

use std::collections::BTreeMap;

use crate::FitError;

/// Exact empirical statistics consumed by the BTER generator.
#[derive(Debug, Clone, PartialEq)]
pub struct BterFit {
    /// Total number of nodes measured (including isolates).
    pub n_nodes: usize,
    /// Distinct undirected non-self-loop edges measured.
    pub n_edges: usize,
    /// Sorted `(degree, node_count)` pairs covering every node (`sum(count) == n_nodes`).
    pub degree_counts: Vec<(usize, usize)>,
    /// Sorted `(degree, mean_local_clustering)` pairs for every observed `degree >= 2`.
    pub clustering_by_degree: Vec<(usize, f64)>,
}

/// `usize` count -> `f64`, exact below `2^53`.
#[inline]
#[allow(
    clippy::cast_precision_loss,
    reason = "graph counts in memory are orders of magnitude below 2^53"
)]
const fn count_to_f64(n: usize) -> f64 {
    n as f64
}

/// Measure the empirical degree distribution and per-degree mean local clustering
/// coefficient of an undirected graph.
///
/// Self-loops are ignored and duplicate / reversed edges are deduplicated so
/// counts reflect the underlying simple undirected graph. Triangles are counted
/// exactly via Chiba–Nishizeki degree-oriented adjacency intersections in
/// `O(E^{3/2})` time.
///
/// # Errors
/// Returns [`FitError::EdgeOutOfRange`] if any edge endpoint is `>= n_nodes`.
pub fn fit_bter(n_nodes: usize, edges: &[(usize, usize)]) -> Result<BterFit, FitError> {
    let mut canonical: Vec<(usize, usize)> = Vec::with_capacity(edges.len());
    for &(u, v) in edges {
        if u >= n_nodes {
            return Err(FitError::EdgeOutOfRange { node: u, n_nodes });
        }
        if v >= n_nodes {
            return Err(FitError::EdgeOutOfRange { node: v, n_nodes });
        }
        if u != v {
            canonical.push(if u < v { (u, v) } else { (v, u) });
        }
    }
    canonical.sort_unstable();
    canonical.dedup();
    let n_edges = canonical.len();

    let mut degrees = vec![0usize; n_nodes];
    for &(u, v) in &canonical {
        degrees[u] += 1;
        degrees[v] += 1;
    }

    // Degree-oriented adjacency lists (lower degree -> higher degree, tie-break by id)
    // bound out-degree by O(sqrt(E)) for exact Chiba–Nishizeki triangle counting.
    let mut oriented: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for &(u, v) in &canonical {
        if (degrees[u], u) < (degrees[v], v) {
            oriented[u].push(v);
        } else {
            oriented[v].push(u);
        }
    }
    for nbrs in &mut oriented {
        nbrs.sort_unstable();
    }

    let mut triangles = vec![0u64; n_nodes];
    for (u, nbrs_u) in oriented.iter().enumerate() {
        for &v in nbrs_u {
            let nbrs_v = &oriented[v];
            let mut i = 0usize;
            let mut j = 0usize;
            while i < nbrs_u.len() && j < nbrs_v.len() {
                match nbrs_u[i].cmp(&nbrs_v[j]) {
                    std::cmp::Ordering::Less => i += 1,
                    std::cmp::Ordering::Greater => j += 1,
                    std::cmp::Ordering::Equal => {
                        let w = nbrs_u[i];
                        triangles[u] += 1;
                        triangles[v] += 1;
                        triangles[w] += 1;
                        i += 1;
                        j += 1;
                    }
                }
            }
        }
    }

    let mut deg_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut cc_sums: BTreeMap<usize, f64> = BTreeMap::new();
    for u in 0..n_nodes {
        let d = degrees[u];
        *deg_counts.entry(d).or_insert(0) += 1;
        if d >= 2 {
            let pairs = count_to_f64(d) * count_to_f64(d - 1) / 2.0;
            #[allow(
                clippy::cast_precision_loss,
                reason = "per-node triangle count is bounded by (d choose 2) << 2^53"
            )]
            let cc = (triangles[u] as f64) / pairs;
            *cc_sums.entry(d).or_insert(0.0) += cc;
        }
    }

    let degree_counts: Vec<(usize, usize)> = deg_counts.iter().map(|(&d, &c)| (d, c)).collect();
    let clustering_by_degree: Vec<(usize, f64)> = cc_sums
        .into_iter()
        .map(|(d, sum)| {
            let cnt = deg_counts.get(&d).copied().unwrap_or(1);
            (d, (sum / count_to_f64(cnt)).clamp(0.0, 1.0))
        })
        .collect();

    Ok(BterFit {
        n_nodes,
        n_edges,
        degree_counts,
        clustering_by_degree,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn triangle_and_pendant_exact_fit() {
        // Triangle (0, 1, 2) + pendant edge (2, 3) + isolate 4.
        // Degrees: 0->2 (cc=1.0), 1->2 (cc=1.0), 2->3 (cc=1/3), 3->1, 4->0.
        let edges = [(0, 1), (1, 2), (0, 2), (2, 3), (2, 1), (0, 0)];
        let fit = fit_bter(5, &edges).unwrap();
        assert_eq!(fit.n_nodes, 5);
        assert_eq!(fit.n_edges, 4);
        assert_eq!(fit.degree_counts, vec![(0, 1), (1, 1), (2, 2), (3, 1)]);
        assert_eq!(fit.clustering_by_degree.len(), 2);
        assert!((fit.clustering_by_degree[0].1 - 1.0).abs() < 1e-12);
        assert!((fit.clustering_by_degree[1].1 - (1.0 / 3.0)).abs() < 1e-12);
    }

    #[test]
    fn out_of_range_edge_is_refused() {
        let err = fit_bter(3, &[(0, 3)]).unwrap_err();
        assert_eq!(
            err,
            FitError::EdgeOutOfRange {
                node: 3,
                n_nodes: 3
            }
        );
    }
}
