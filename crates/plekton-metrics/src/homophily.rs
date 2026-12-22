// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Node/edge homophily, adjusted homophily, and label informativeness.
//!
//! Modern GNN homophily diagnostics follow O. Platonov, D. Kuznedelev,
//! A. Babenko, and L. Prokhorenkova, "Characterizing Graph Datasets for Node
//! Classification: Homophily-Heterophily Dichotomy and Beyond", *Advances in
//! Neural Information Processing Systems (`NeurIPS`)*, Vol. 36, 2023,
//! DOI `10.52202/075280-0025`.

use std::collections::HashMap;

use crate::{label_of, MissingLabel};

/// Compute graph homophily: the fraction of edges whose two endpoints belong
/// to the same community (label class).
///
/// Defined for every labelling as soon as there is an edge, a single community
/// included: when every node is in one community, every edge stays inside it and
/// the homophily is `1.0`. Whether a graph carries labels at all is for the
/// caller to say — this function always has some — so a caller without labels
/// must not pass a stand-in such as all-zero communities and report the result.
///
/// Returns `Ok(None)` rather than `Ok(Some(0.0))` only when there is no edge to
/// measure, because `0.0` is also a real answer — a perfectly heterophilous graph:
///
/// | case | result |
/// |---|---|
/// | no edges to measure | `Ok(None)` |
/// | edges, a single community | `Ok(Some(1.0))` |
/// | edges and labels exist, none intra-community | `Ok(Some(0.0))` |
/// | an endpoint outside `communities` | `Err(MissingLabel)` |
///
/// Pair the `None` with a [`crate::skipped::SkippedMetric`] saying so.
///
/// # Arguments
/// * `edges`       – Canonical edge list; each pair satisfies `source < target`.
/// * `communities` – Community index for each node, indexed by node ID.
///
/// # Errors
/// [`MissingLabel`] when an edge endpoint has no entry in `communities`.
///
/// # Examples
/// ```
/// use plekton_metrics::homophily::compute_homophily;
///
/// // Two edges: one intra-community, one inter-community → 0.5
/// let communities = [0, 0, 1];
/// assert_eq!(
///     compute_homophily(&[(0, 1), (1, 2)], &communities),
///     Ok(Some(0.5))
/// );
///
/// // A single community: every edge stays inside it
/// assert_eq!(compute_homophily(&[(0, 1)], &[0, 0]), Ok(Some(1.0)));
///
/// // No edge, nothing to measure
/// assert_eq!(compute_homophily(&[], &[0, 1]), Ok(None));
///
/// // An endpoint without a community is an error, not a panic
/// assert!(compute_homophily(&[(0, 5)], &[0, 1]).is_err());
/// ```
pub fn compute_homophily(
    edges: &[(usize, usize)],
    communities: &[usize],
) -> Result<Option<f64>, MissingLabel> {
    try_homophily_of(edges.iter().map(|&edge| Ok(edge)), communities)
}

/// [`compute_homophily`] over edges that may fail to convert, without copying
/// them.
///
/// This is the one implementation of edge homophily: [`compute_homophily`] calls
/// it, and so do the `plekton` generators, whose `(i64, i64)` edges reach it
/// through a fallible conversion to node indices. The count stops at the first
/// `Err`, which is returned.
///
/// # Errors
/// The first `Err` that `edges` yields, or a [`MissingLabel`] (converted into
/// `E`) for an endpoint outside `communities`.
pub fn try_homophily_of<I, E>(edges: I, communities: &[usize]) -> Result<Option<f64>, E>
where
    I: IntoIterator<Item = Result<(usize, usize), E>>,
    E: From<MissingLabel>,
{
    let (mut n_edges, mut n_matching) = (0_usize, 0_usize);
    for edge in edges {
        let (source, target) = edge?;
        n_edges += 1;
        if label_of(communities, source)? == label_of(communities, target)? {
            n_matching += 1;
        }
    }
    Ok((n_edges > 0).then(|| crate::count_to_f64(n_matching) / crate::count_to_f64(n_edges)))
}

/// Compute node homophily: the mean over all nodes of degree `> 0` of the
/// fraction of their neighbours sharing the same label.
///
/// Undirected semantics: every edge `(u, v)` with `u != v` contributes one
/// neighbour to `u` and one to `v` (self-loops are ignored). Isolated nodes
/// are excluded from the average; returns `None` if no node has degree `> 0`
/// (or if `n_nodes > labels.len()`).
///
/// # Examples
/// ```
/// use plekton_metrics::homophily::node_homophily;
///
/// // Star centered at node 0 (label 0) with leaves 1 (label 0) and 2 (label 1):
/// // node 0: 1/2, node 1: 1/1, node 2: 0/1 → mean = (0.5 + 1.0 + 0.0) / 3 = 0.5.
/// assert_eq!(
///     node_homophily(3, &[(0, 1), (0, 2)], &[0, 0, 1]),
///     Some(0.5)
/// );
/// assert_eq!(node_homophily(3, &[], &[0, 0, 1]), None);
/// ```
#[must_use]
pub fn node_homophily(n_nodes: usize, edges: &[(usize, usize)], labels: &[usize]) -> Option<f64> {
    if n_nodes == 0 || labels.len() < n_nodes || edges.is_empty() {
        return None;
    }
    let mut deg = vec![0usize; n_nodes];
    let mut same = vec![0usize; n_nodes];
    for &(u, v) in edges {
        if u >= n_nodes || v >= n_nodes || u == v {
            continue;
        }
        deg[u] += 1;
        deg[v] += 1;
        if labels[u] == labels[v] {
            same[u] += 1;
            same[v] += 1;
        }
    }
    let mut sum = 0.0_f64;
    let mut active = 0usize;
    for u in 0..n_nodes {
        if deg[u] > 0 {
            sum += crate::count_to_f64(same[u]) / crate::count_to_f64(deg[u]);
            active += 1;
        }
    }
    (active > 0).then(|| sum / crate::count_to_f64(active))
}

/// Compute degree-adjusted homophily (Platonov et al., `NeurIPS` 2023):
///
/// ```text
/// h_adj = (h_edge − Σ_c p̄_c²) / (1 − Σ_c p̄_c²),   p̄_c = D_c / (2E),
/// ```
///
/// where `D_c = Σ_{v: y_v = c} d(v)` is the total degree of class `c`.
/// Adjusted homophily corrects class-imbalance bias in raw edge homophily:
/// random edge assignment yields `0.0` regardless of class proportions, full
/// homophily yields `1.0`, and negative values indicate heterophily.
///
/// Returns `Ok(None)` when there are no edges or when all incident nodes share
/// a single label (`1 − Σ_c p̄_c² == 0`).
///
/// # Errors
/// [`MissingLabel`] when an edge endpoint has no entry in `labels`.
///
/// # Examples
/// ```
/// use plekton_metrics::homophily::adjusted_homophily;
///
/// // Perfectly heterophilous bipartite graph across two equal-degree classes → -1.0.
/// assert_eq!(
///     adjusted_homophily(&[(0, 2), (1, 3)], &[0, 0, 1, 1]),
///     Ok(Some(-1.0))
/// );
/// assert_eq!(adjusted_homophily(&[(0, 1)], &[0, 0]), Ok(None));
/// ```
pub fn adjusted_homophily(
    edges: &[(usize, usize)],
    labels: &[usize],
) -> Result<Option<f64>, MissingLabel> {
    if edges.is_empty() {
        return Ok(None);
    }
    let mut class_deg: HashMap<usize, usize> = HashMap::new();
    let mut same_edges = 0usize;
    for &(u, v) in edges {
        let lu = label_of(labels, u)?;
        let lv = label_of(labels, v)?;
        *class_deg.entry(lu).or_insert(0) += 1;
        *class_deg.entry(lv).or_insert(0) += 1;
        if lu == lv {
            same_edges += 1;
        }
    }
    if class_deg.len() < 2 {
        return Ok(None);
    }
    let mut ordered: Vec<(usize, usize)> = class_deg.into_iter().collect();
    ordered.sort_unstable_by_key(|&(cat, _)| cat);
    let two_e = crate::count_to_f64(2 * edges.len());
    let random: f64 = ordered
        .iter()
        .map(|&(_, d)| {
            let share = crate::count_to_f64(d) / two_e;
            share * share
        })
        .sum();
    let denom = 1.0 - random;
    if denom <= 0.0 {
        return Ok(None);
    }
    let h_edge = crate::count_to_f64(same_edges) / crate::count_to_f64(edges.len());
    Ok(Some((h_edge - random) / denom))
}

/// Compute label informativeness `LI = I(y_u; y_v) / H(y)` over the degree-weighted
/// endpoint distribution of undirected edges (Platonov et al., `NeurIPS` 2023).
///
/// Each undirected edge `{u, v}` contributes both ordered endpoint pairs
/// `(y_u, y_v)` and `(y_v, y_u)` to the joint distribution `p(c_1, c_2)`, with
/// marginal `p̄(c) = D_c / (2E)`. `LI ∈ [0, 1]` captures how much information a
/// neighbour's label carries about a node's label: both purely homophilous and
/// purely bipartite 2-class heterophilous graphs achieve `LI = 1.0`, while
/// label-independent graphs achieve `LI ≈ 0.0`.
///
/// Returns `Ok(None)` when there are no edges or when the marginal entropy
/// `H(y)` is zero (all incident nodes share one class).
///
/// # Errors
/// [`MissingLabel`] when an edge endpoint has no entry in `labels`.
///
/// # Examples
/// ```
/// use plekton_metrics::homophily::label_informativeness;
///
/// // Perfectly bipartite 2-class graph: heterophilous (h_edge = 0) yet fully informative (LI = 1).
/// let li = label_informativeness(&[(0, 2), (1, 3)], &[0, 0, 1, 1]);
/// assert!(matches!(li, Ok(Some(v)) if (v - 1.0).abs() < 1e-12));
/// assert_eq!(label_informativeness(&[(0, 1)], &[0, 0]), Ok(None));
/// ```
pub fn label_informativeness(
    edges: &[(usize, usize)],
    labels: &[usize],
) -> Result<Option<f64>, MissingLabel> {
    if edges.is_empty() {
        return Ok(None);
    }
    let mut class_deg: HashMap<usize, usize> = HashMap::new();
    let mut pair_counts: HashMap<(usize, usize), usize> = HashMap::new();
    for &(u, v) in edges {
        let lu = label_of(labels, u)?;
        let lv = label_of(labels, v)?;
        *class_deg.entry(lu).or_insert(0) += 1;
        *class_deg.entry(lv).or_insert(0) += 1;
        *pair_counts.entry((lu, lv)).or_insert(0) += 1;
        *pair_counts.entry((lv, lu)).or_insert(0) += 1;
    }
    if class_deg.len() < 2 {
        return Ok(None);
    }

    let two_e = crate::count_to_f64(2 * edges.len());
    let mut ordered_marginals: Vec<(usize, usize)> =
        class_deg.iter().map(|(&c, &d)| (c, d)).collect();
    ordered_marginals.sort_unstable_by_key(|&(cat, _)| cat);
    let entropy: f64 = ordered_marginals
        .iter()
        .map(|&(_, d)| {
            let p = crate::count_to_f64(d) / two_e;
            -p * p.ln()
        })
        .sum();
    if entropy <= 0.0 {
        return Ok(None);
    }

    let mut ordered_pairs: Vec<((usize, usize), usize)> = pair_counts.into_iter().collect();
    ordered_pairs.sort_unstable_by_key(|&(pair, _)| pair);
    let mi: f64 = ordered_pairs
        .iter()
        .map(|&((c1, c2), cnt)| {
            let p_joint = crate::count_to_f64(cnt) / two_e;
            let p1 = crate::count_to_f64(class_deg[&c1]) / two_e;
            let p2 = crate::count_to_f64(class_deg[&c2]) / two_e;
            p_joint * (p_joint / (p1 * p2)).ln()
        })
        .sum();

    Ok(Some((mi / entropy).clamp(0.0, 1.0)))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unwrap keeps test assertions terse")]
mod tests {
    use super::*;

    #[test]
    fn a_single_community_is_fully_homophilous() {
        // All-zero communities are one community, not "unlabelled".
        assert_eq!(
            compute_homophily(&[(0, 1), (1, 2)], &[0, 0, 0]).map(|h| h.map(f64::to_bits)),
            Ok(Some(1.0_f64.to_bits()))
        );
        assert_eq!(
            compute_homophily(&[(0, 1)], &[3, 3]).map(|h| h.map(f64::to_bits)),
            Ok(Some(1.0_f64.to_bits()))
        );
    }

    #[test]
    fn no_edge_means_no_homophily() {
        assert_eq!(compute_homophily(&[], &[0, 1]), Ok(None));
        assert_eq!(compute_homophily(&[], &[]), Ok(None));
    }

    #[derive(Debug, PartialEq)]
    enum Conversion {
        Negative,
        Missing(MissingLabel),
    }

    impl From<MissingLabel> for Conversion {
        fn from(missing: MissingLabel) -> Self {
            Self::Missing(missing)
        }
    }

    #[test]
    fn a_failed_conversion_stops_the_count() {
        let edges = [Ok((0, 1)), Err(Conversion::Negative), Ok((1, 2))];
        assert_eq!(
            try_homophily_of(edges, &[0, 0, 1]),
            Err(Conversion::Negative)
        );
        let unlabelled: [Result<_, Conversion>; 1] = [Ok((0, 7))];
        assert_eq!(
            try_homophily_of(unlabelled, &[0, 0, 1]),
            Err(Conversion::Missing(MissingLabel {
                node: 7,
                n_labels: 3
            }))
        );
    }

    #[test]
    fn an_endpoint_without_a_label_is_an_error_not_a_panic() {
        // B20: labels[5] on a slice of 3 panicked in all three.
        let (edges, labels) = ([(0, 1), (1, 5)], [0, 1, 0]);
        let missing = Err(MissingLabel {
            node: 5,
            n_labels: 3,
        });
        assert_eq!(compute_homophily(&edges, &labels), missing);
        assert_eq!(adjusted_homophily(&edges, &labels), missing);
        assert_eq!(label_informativeness(&edges, &labels), missing);
    }

    #[test]
    fn node_homophily_excludes_isolates_and_matches_hand_calc() {
        // Node 3 is isolated and must not dilute the average.
        let edges = [(0, 1), (0, 2)];
        let labels = [0, 0, 1, 0];
        let nh = node_homophily(4, &edges, &labels).unwrap();
        assert!((nh - 0.5).abs() < 1e-12);
        assert_eq!(node_homophily(4, &[], &labels), None);
    }

    #[test]
    fn adjusted_homophily_and_li_handle_imbalance_bipartite_and_single_class() {
        // Pure homophily across two classes: h_adj = 1.0, LI = 1.0.
        let homo_edges = [(0, 1), (2, 3)];
        let labels = [0, 0, 1, 1];
        assert!((adjusted_homophily(&homo_edges, &labels).unwrap().unwrap() - 1.0).abs() < 1e-12);
        assert!(
            (label_informativeness(&homo_edges, &labels)
                .unwrap()
                .unwrap()
                - 1.0)
                .abs()
                < 1e-12
        );

        // Complete bipartite K_{2,2}: h_edge = 0, h_adj = -1, LI = 1.0.
        let bip_edges = [(0, 2), (0, 3), (1, 2), (1, 3)];
        assert!((adjusted_homophily(&bip_edges, &labels).unwrap().unwrap() + 1.0).abs() < 1e-12);
        assert!((label_informativeness(&bip_edges, &labels).unwrap().unwrap() - 1.0).abs() < 1e-12);

        // Product-measure class distribution (exact independence):
        // 90/10 split: 81 (0,0), 9 (0,1), 9 (1,0) -> 18 cross edges, 1 (1,1) => 100 edges.
        // Wait: 81 intra-0, 18 inter-(0,1), 1 intra-1 => p_0 = (162+18)/200 = 0.9, p_1 = 0.1.
        // h_edge = 82/100 = 0.82 = 0.9^2 + 0.1^2 => h_adj = 0.0, LI = 0.0!
        let mut ind_edges = Vec::new();
        for _ in 0..81 {
            ind_edges.push((0, 1)); // (0, 0)
        }
        for _ in 0..18 {
            ind_edges.push((0, 2)); // (0, 1)
        }
        ind_edges.push((2, 3)); // (1, 1)
        assert!(
            adjusted_homophily(&ind_edges, &labels)
                .unwrap()
                .unwrap()
                .abs()
                < 1e-12
        );
        assert!(
            label_informativeness(&ind_edges, &labels)
                .unwrap()
                .unwrap()
                .abs()
                < 1e-12
        );

        // Single class / edgeless -> None (never fabricated 0.0).
        assert_eq!(adjusted_homophily(&[(0, 1)], &[0, 0]), Ok(None));
        assert_eq!(label_informativeness(&[(0, 1)], &[0, 0]), Ok(None));
        assert_eq!(adjusted_homophily(&[], &labels), Ok(None));
        assert_eq!(label_informativeness(&[], &labels), Ok(None));
    }

    #[test]
    fn node_homophily_asymmetric_edges_bounds_and_three_class_metrics() {
        // Asymmetric star: hub 0 (label 0) connected to 1 (0), 2 (0), 3 (1).
        // node 0: 2/3, node 1: 1, node 2: 1, node 3: 0 -> mean = (2/3 + 2) / 4 = 2/3.
        let edges = [(0, 1), (0, 2), (0, 3), (0, 0), (0, 99), (99, 0)];
        let labels = [0, 0, 0, 1];
        let nh = node_homophily(4, &edges, &labels).unwrap();
        assert!((nh - (2.0 / 3.0)).abs() < 1e-12, "got {nh}");

        // Non-star (path 0-1-2-3 with labels [0, 0, 0, 1]):
        // node 0: 1/1, node 1: 2/2, node 2: 1/2, node 3: 0/1 -> mean = 2.5 / 4 = 0.625.
        let path_nh = node_homophily(4, &[(0, 1), (1, 2), (2, 3)], &[0, 0, 0, 1]).unwrap();
        assert!((path_nh - 0.625).abs() < 1e-12, "got {path_nh}");

        // Guard branches: n_nodes == 0, short labels, self-loops only -> None.
        assert_eq!(node_homophily(0, &[(0, 1)], &[]), None);
        assert_eq!(node_homophily(4, &[(0, 1)], &[0, 0]), None);
        assert_eq!(node_homophily(2, &[(0, 0)], &[0, 1]), None);

        // 3-class graph exercises class_deg.len() > 2 in adjusted_homophily & LI.
        let three_edges = [(0, 1), (2, 3), (4, 5)];
        let three_labels = [0, 0, 1, 1, 2, 2];
        assert!(
            (adjusted_homophily(&three_edges, &three_labels)
                .unwrap()
                .unwrap()
                - 1.0)
                .abs()
                < 1e-12
        );
        assert!(
            (label_informativeness(&three_edges, &three_labels)
                .unwrap()
                .unwrap()
                - 1.0)
                .abs()
                < 1e-12
        );
    }
}
