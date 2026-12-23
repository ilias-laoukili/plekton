// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Mean local clustering-coefficient computation.

use std::cmp::Ordering;

/// Maximum number of nodes for which the clustering-coefficient computation
/// is attempted.
///
/// The local clustering coefficient requires iterating over every node's
/// neighbour set and counting shared neighbours, which has cost
/// `O(E · max_degree)`. For graphs larger than this threshold the computation
/// is skipped and [`compute_clustering_coefficient`] returns `None`.
pub const CLUSTERING_THRESHOLD: usize = 10_000;

/// Compute the mean local clustering coefficient of the graph.
///
/// For a node `v` with degree `d_v ≥ 2`, the local clustering coefficient is:
///
/// ```text
/// c_v = |{ edges (u,w) : u,w ∈ N(v) }| / (d_v * (d_v - 1) / 2)
/// ```
///
/// where `N(v)` is the neighbour set of `v`. The mean is taken over all nodes;
/// nodes with degree 0 or 1 contribute `0.0` to the sum.
///
/// Returns `None` when `n_nodes > CLUSTERING_THRESHOLD` (the adjacency
/// intersection is `O(E · max_degree)` and becomes prohibitive for large graphs),
/// and `None` for a graph with no node, where the mean would be over nothing.
/// An edgeless graph with at least one node gives `Some(0.0)`: every node has
/// degree below 2 and contributes `0.0`, as above.
///
/// # Arguments
/// * `n_nodes` – Total number of nodes.
/// * `edges`   – Canonical edge list; each pair satisfies `source < target`.
///
/// # Examples
/// ```
/// use plekton_metrics::clustering::compute_clustering_coefficient;
///
/// // Complete triangle: every node sees both neighbours connected → coefficient 1.0
/// assert_eq!(
///     compute_clustering_coefficient(3, &[(0, 1), (0, 2), (1, 2)]),
///     Some(1.0),
/// );
///
/// // No node: no mean to take. Nodes without edges: each counts 0.
/// assert_eq!(compute_clustering_coefficient(0, &[]), None);
/// assert_eq!(compute_clustering_coefficient(5, &[]), Some(0.0));
/// ```
#[must_use]
pub fn compute_clustering_coefficient(n_nodes: usize, edges: &[(usize, usize)]) -> Option<f64> {
    if n_nodes > CLUSTERING_THRESHOLD || n_nodes == 0 {
        return None;
    }
    if edges.is_empty() {
        return Some(0.0);
    }

    let (degrees, oriented) = crate::oriented_simple_adjacency(n_nodes, edges);

    // Exact O(E^{3/2}) Chiba–Nishizeki triangle counting: every triangle {u, v, w}
    // is visited once at its lowest-degree endpoint u and credited to all three nodes.
    let mut triangles = vec![0usize; n_nodes];
    for (u, nbrs_u) in oriented.iter().enumerate() {
        for &v in nbrs_u {
            let nbrs_v = &oriented[v];
            let mut i = 0usize;
            let mut j = 0usize;
            while i < nbrs_u.len() && j < nbrs_v.len() {
                match nbrs_u[i].cmp(&nbrs_v[j]) {
                    Ordering::Less => i += 1,
                    Ordering::Greater => j += 1,
                    Ordering::Equal => {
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

    // Sum sequentially in node order so floating-point reduction is deterministic.
    let mut total_coefficient = 0.0_f64;
    for node_id in 0..n_nodes {
        let degree = degrees[node_id];
        if degree >= 2 {
            let max_possible_triangle_pairs = (degree * (degree - 1)) / 2;
            total_coefficient += crate::count_to_f64(triangles[node_id])
                / crate::count_to_f64(max_possible_triangle_pairs);
        }
    }

    Some(total_coefficient / crate::count_to_f64(n_nodes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_loops_and_duplicate_edges_do_not_corrupt_clustering() {
        assert_eq!(compute_clustering_coefficient(1, &[(0, 0)]), Some(0.0));
        let tri = [(0, 1), (1, 0), (0, 2), (1, 2), (0, 1)];
        let c = compute_clustering_coefficient(3, &tri).unwrap_or(0.0);
        assert!((c - 1.0).abs() < 1e-12, "got {c}");
    }

    #[test]
    fn threshold_and_star_clustering() {
        assert_eq!(
            compute_clustering_coefficient(CLUSTERING_THRESHOLD + 1, &[(0, 1)]),
            None
        );
        assert_eq!(
            compute_clustering_coefficient(4, &[(0, 1), (0, 2), (0, 3)]),
            Some(0.0)
        );
    }

    #[test]
    fn chiba_nishizeki_matches_exact_wheel_and_hub_clustering_and_transitivity() {
        // Wheel graph W_n (hub 0 connected to a cycle 1..=k):
        // Each rim node has degree 3 and 2 triangles -> local clustering 2/3.
        // Hub has degree k and k triangles -> local clustering 2/(k-1).
        let k = 100usize;
        let mut edges = Vec::with_capacity(2 * k);
        for i in 1..=k {
            edges.push((0, i));
            let next = if i == k { 1 } else { i + 1 };
            edges.push((i.min(next), i.max(next)));
        }
        let expected_cc = crate::count_to_f64(k)
            .mul_add(2.0 / 3.0, 2.0 / crate::count_to_f64(k - 1))
            / crate::count_to_f64(k + 1);
        let got_cc = compute_clustering_coefficient(k + 1, &edges).unwrap_or(0.0);
        assert!(
            (got_cc - expected_cc).abs() < 1e-12,
            "got_cc={got_cc}, expected={expected_cc}"
        );

        let got_tr = crate::transitivity::transitivity(k + 1, &edges).unwrap_or(0.0);
        // Triangles = k; wedges = k*(k-1)/2 (at hub) + k*3 (at rim).
        let expected_tr =
            (3.0 * crate::count_to_f64(k)) / crate::count_to_f64(k * (k - 1) / 2 + 3 * k);
        assert!(
            (got_tr - expected_tr).abs() < 1e-12,
            "got_tr={got_tr}, expected={expected_tr}"
        );
    }
}
