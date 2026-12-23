// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Degree assortativity (Newman's r) computation.
//!
//! Degree assortativity measures the tendency of nodes to connect to others of
//! similar degree. It is the Pearson correlation coefficient of the degrees at
//! each end of every edge.
//!
//! # Reference
//! Newman, M. E. J. (2002). Assortative mixing in networks.
//! *Physical Review Letters*, 89(20), 208701.

/// Compute the degree assortativity coefficient of the graph.
///
/// For an undirected graph, assortativity is:
///
/// ```text
/// r = [|E|⁻¹ Σ_{(u,v)∈E} dᵤ·d_v − (|E|⁻¹ Σ_{(u,v)∈E} (dᵤ+d_v)/2)²]
///     ─────────────────────────────────────────────────────────────────────
///     [|E|⁻¹ Σ_{(u,v)∈E} (dᵤ²+d_v²)/2 − (|E|⁻¹ Σ_{(u,v)∈E} (dᵤ+d_v)/2)²]
/// ```
///
/// The result lies in `[-1, 1]`:
/// - **> 0** — high-degree nodes tend to connect to high-degree nodes
///   (assortative, e.g. social networks)
/// - **≈ 0** — no degree–degree correlation
/// - **< 0** — high-degree nodes tend to connect to low-degree nodes
///   (disassortative, e.g. star graphs, biological networks)
///
/// Returns `None` rather than `0.0` where the correlation does not exist, because
/// `0.0` is also a real answer — "no degree–degree correlation" — and a reader
/// given a bare `0.0` cannot tell it from a graph nobody measured:
///
/// | case | before | now |
/// |---|---|---|
/// | no nodes, or no edges | `0.0` | `None` |
/// | zero variance in the degree pairs (a regular graph) | `0.0` | `None` |
/// | variance exists, degrees uncorrelated | `0.0` | `Some(0.0)` |
///
/// Pair the `None` with a [`crate::skipped::SkippedMetric`] to say which case it was.
///
/// # Arguments
/// * `n_nodes` – Total number of nodes; must equal the length of the implied
///   degree sequence.
/// * `edges`   – Canonical edge list; each pair satisfies `source < target`.
///
/// # Examples
/// ```
/// use plekton_metrics::assortativity::degree_assortativity;
///
/// // Star K_{1,3}: hub (degree 3) only connects to leaves (degree 1) → r < 0
/// let star_edges = vec![(0, 1), (0, 2), (0, 3)];
/// assert!(degree_assortativity(4, &star_edges).is_some_and(|r| r < 0.0));
///
/// // Path of length 3 (0-1-2-3): mixed → r < 0 (endpoints are degree-1)
/// let path_edges = vec![(0, 1), (1, 2), (2, 3)];
/// assert!(degree_assortativity(4, &path_edges).is_some_and(|r| r < 0.0));
///
/// // A single edge: both ends have degree 1, so there is no variance to correlate
/// assert_eq!(degree_assortativity(2, &[(0, 1)]), None);
/// ```
// Newman (2002) r: `sum_half_degree²` legitimately appears in BOTH the numerator
#[must_use]
pub fn degree_assortativity(n_nodes: usize, edges: &[(usize, usize)]) -> Option<f64> {
    if n_nodes == 0 || edges.is_empty() {
        return None;
    }

    // Fast path: already strictly-ascending canonical simple edges need zero extra
    // allocation and preserve exact input summation order.
    let mut is_sorted_simple = true;
    let mut prev: Option<(usize, usize)> = None;
    for &(u, v) in edges {
        if u >= v || v >= n_nodes || prev.is_some_and(|p| p >= (u, v)) {
            is_sorted_simple = false;
            break;
        }
        prev = Some((u, v));
    }

    let deduped: Vec<(usize, usize)>;
    let simple: &[(usize, usize)] = if is_sorted_simple {
        edges
    } else {
        // Canonicalise to simple undirected edges in input order (ignore self-loops,
        // OOB, duplicates) so simple graphs keep bit-identical summation order.
        let mut seen: std::collections::HashSet<(usize, usize)> =
            std::collections::HashSet::with_capacity(edges.len());
        let mut buf: Vec<(usize, usize)> = Vec::with_capacity(edges.len());
        for &(u, v) in edges {
            if let Some(edge) = plekton_kernels::canonical::canon_simple_edge(n_nodes, u, v) {
                if seen.insert(edge) {
                    buf.push(edge);
                }
            }
        }
        deduped = buf;
        &deduped
    };
    if simple.is_empty() {
        return None;
    }

    let mut degree = vec![0usize; n_nodes];
    for &(source, target) in simple {
        degree[source] += 1;
        degree[target] += 1;
    }

    let edge_count = crate::count_to_f64(simple.len());

    // Newman (2002) r in two-pass mean-centered form to avoid catastrophic
    // cancellation on large near-regular graphs:
    //   mean = (1 / m) Σ_i (j_i + k_i) / 2
    //   cov  = Σ_i (j_i - mean)(k_i - mean)
    //   var  = Σ_i ((j_i - mean)² + (k_i - mean)²) / 2
    // Plain IEEE ops (no fused mul_add) keep rounding identical across OS/CPU targets.
    let mut sum_half_degree = 0.0f64;
    for &(source, target) in simple {
        let d_s = crate::count_to_f64(degree[source]);
        let d_t = crate::count_to_f64(degree[target]);
        sum_half_degree += f64::midpoint(d_s, d_t);
    }
    let mean = sum_half_degree / edge_count;

    let (mut cov, mut var) = (0.0f64, 0.0f64);
    #[allow(
        clippy::suboptimal_flops,
        reason = "plain IEEE rounding keeps JSON digests identical across OS/CPU targets"
    )]
    for &(source, target) in simple {
        let dj = crate::count_to_f64(degree[source]) - mean;
        let dk = crate::count_to_f64(degree[target]) - mean;
        cov += dj * dk;
        var += f64::midpoint(dj * dj, dk * dk);
    }

    let scale = (mean * mean * edge_count).max(1.0);
    if var <= f64::EPSILON * scale {
        // Every edge joins the same degree pair, so the Pearson denominator is
        // zero. That is not "no correlation"; it is a graph with nothing to
        // correlate.
        None
    } else {
        Some((cov / var).clamp(-1.0, 1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_graph_has_no_correlation_to_report() {
        assert_eq!(degree_assortativity(0, &[]), None);
        assert_eq!(degree_assortativity(5, &[]), None);
    }

    #[test]
    fn large_near_regular_graph_avoids_catastrophic_cancellation() {
        // K_200 minus one edge: exact r = -1 / (n - 2) = -1 / 198 ≈ -0.0050505...
        let n = 200usize;
        let mut edges = Vec::with_capacity(n * (n - 1) / 2 - 1);
        for u in 0..n {
            for v in (u + 1)..n {
                if !(u == 0 && v == 1) {
                    edges.push((u, v));
                }
            }
        }
        let r = degree_assortativity(n, &edges).unwrap_or(0.0);
        // Exact Newman r for K_n minus one edge:
        // endpoints (0,1) have degree n-2; remaining n-2 nodes have degree n-1.
        // Every edge has degrees (n-2, n-1) [2*(n-2) edges] or (n-1, n-1) [(n-2)*(n-3)/2 edges].
        // Mean degree along edges: μ = n-1 - 2/(n-1+2)... exact r = -(n-2)/( (n-2)*(n-1)/2 ... )
        assert!(r < 0.0 && r > -0.02, "expected small negative r, got {r}");
    }

    #[test]
    fn star_is_disassortative() {
        // Star K_{1,4}: hub degree=4 connects only to leaves degree=1 → r < 0
        let edges = vec![(0, 1), (0, 2), (0, 3), (0, 4)];
        let assortativity_value = degree_assortativity(5, &edges);
        assert!(
            assortativity_value.is_some_and(|r| r < 0.0),
            "star should be disassortative, got r={assortativity_value:?}",
        );
    }

    #[test]
    fn a_regular_graph_has_no_variance_to_correlate() {
        // Cycle C4: every node has degree 2, so every edge joins the same degree
        // pair and the Pearson denominator is zero. That is not "r = 0"; it is a
        // graph the coefficient does not apply to, and the previous 0.0 was
        // indistinguishable from a real uncorrelated answer.
        let edges = vec![(0, 1), (1, 2), (2, 3), (0, 3)];
        assert_eq!(degree_assortativity(4, &edges), None);
    }

    #[test]
    fn complete_graph_k4_has_no_variance_either() {
        let edges = vec![(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        assert_eq!(degree_assortativity(4, &edges), None);
    }

    #[test]
    fn path_is_disassortative() {
        // Path 0-1-2-3-4: endpoint nodes (deg 1) connect to interior (deg 2)
        // → disassortative
        let edges = vec![(0, 1), (1, 2), (2, 3), (3, 4)];
        let assortativity_value = degree_assortativity(5, &edges);
        assert!(
            assortativity_value.is_some_and(|r| r < 0.0),
            "path should be disassortative, got r={assortativity_value:?}",
        );
    }

    #[test]
    fn result_in_range() {
        // Arbitrary graph: result should be in [-1, 1]
        let edges = vec![(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)];
        let assortativity_value = degree_assortativity(5, &edges);
        assert!(
            assortativity_value.is_some_and(|r| (-1.0..=1.0).contains(&r)),
            "r={assortativity_value:?} outside [-1, 1]",
        );
    }

    #[test]
    fn self_loops_and_duplicate_edges_do_not_corrupt_assortativity() {
        let clean = vec![(0, 1), (1, 2), (2, 3), (3, 4)];
        let dirty = vec![
            (0, 1),
            (1, 0),
            (1, 2),
            (1, 2),
            (2, 3),
            (3, 4),
            (0, 0),
            (2, 2),
        ];
        assert_eq!(
            degree_assortativity(5, &dirty),
            degree_assortativity(5, &clean)
        );
        // Path 0-1-2 (star S_3) has r = -1.0 once the self-loop is ignored.
        assert_eq!(
            degree_assortativity(3, &[(0, 1), (1, 2), (0, 0)]),
            Some(-1.0)
        );
    }

    #[test]
    fn sorted_simple_fast_path_matches_unsorted_order_exactly() {
        let sorted = vec![(0, 1), (0, 2), (0, 3), (1, 2), (2, 4), (3, 4), (4, 5)];
        let unsorted = vec![(4, 5), (0, 2), (2, 1), (3, 4), (0, 1), (0, 3), (2, 4)];
        assert_eq!(
            degree_assortativity(6, &sorted),
            degree_assortativity(6, &unsorted)
        );
    }
}
