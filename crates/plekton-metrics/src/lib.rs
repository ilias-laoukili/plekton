// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Shared graph-metric primitives for the `plekton` workspace.
//!
//! This crate provides canonical, reusable implementations of structural
//! metrics over plain edge lists with zero coupling to any graph type.
//!
//! # Modules
//!
//! | Module | Metric |
//! |---|---|
//! | [`components`]     | Connected-component count (BFS, O(V + E)) |
//! | [`homophily`]      | Edge/node/adjusted homophily and label informativeness |
//! | [`dirichlet`]      | Unnormalized & normalized Dirichlet energy of node features |
//! | [`clustering`]     | Mean local clustering coefficient (`O(E · max_degree)`) |
//! | [`transitivity`]   | Global clustering coefficient / transitivity |
//! | [`degree_distribution`] | Degree sequence, its summary, and a two-sample KS distance |
//! | [`density`]        | Graph density — ratio of edges to maximum possible |
//! | [`assortativity`]  | Degree assortativity (Newman's r) |
//! | [`mixing`]         | Attribute mixing: within share, random rate, Newman's r |
//! | [`similarity`]     | Per-edge similarity scores (Jaccard, Adamic-Adar, …) |
//! | [`skipped`]        | `SkippedMetric` — why a metric came back `None` |
//!
//! All functions operate on a plain `&[(usize, usize)]` edge list and a
//! `usize` node count, with no coupling to any specific graph type.

pub mod assortativity;
pub mod clustering;
pub mod components;
pub mod degree_distribution;
pub mod density;
pub mod dirichlet;
pub mod homophily;
pub mod mixing;
pub mod similarity;
pub mod skipped;
#[doc(hidden)]
pub mod stop;
pub mod transitivity;

use std::fmt;

use rayon::prelude::*;

/// `usize` count -> `f64`, exact for every count below 2^53.
///
/// It used to go through `u32` and saturate at `u32::MAX`, so any count from
/// 2^32 up came out wrong; `f64` holds every integer up to 2^53 exactly, far
/// beyond any node or edge count.
#[inline]
#[must_use]
#[allow(
    clippy::cast_precision_loss,
    reason = "exact below 2^53, which no node or edge count gets near"
)]
pub const fn count_to_f64(n: usize) -> f64 {
    n as f64
}

/// An edge endpoint with no entry in `labels`.
///
/// The label-based metrics ([`homophily::compute_homophily`],
/// [`homophily::adjusted_homophily`], [`homophily::label_informativeness`] and
/// [`mixing::attribute_mixing`]) return it rather than index past the slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissingLabel {
    /// The endpoint without a label.
    pub node: usize,
    /// `labels.len()`: the labelled nodes are `0..n_labels`.
    pub n_labels: usize,
}

impl fmt::Display for MissingLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "edge references node {}, but labels cover only nodes 0..{}",
            self.node, self.n_labels
        )
    }
}

impl std::error::Error for MissingLabel {}

/// The label of `node`, or [`MissingLabel`] when `labels` has none.
pub(crate) fn label_of(labels: &[usize], node: usize) -> Result<usize, MissingLabel> {
    labels.get(node).copied().ok_or(MissingLabel {
        node,
        n_labels: labels.len(),
    })
}

/// Build sorted, deduplicated undirected neighbour lists.
///
/// Out-of-bounds edges are skipped. Self-loops are skipped when `ignore_self_loops`
/// is `true`, otherwise counted once.
pub(crate) fn sorted_neighbours(
    n_nodes: usize,
    edges: &[(usize, usize)],
    ignore_self_loops: bool,
) -> Vec<Vec<usize>> {
    let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for &(u, v) in edges {
        if u >= n_nodes || v >= n_nodes {
            continue;
        }
        if u == v {
            if !ignore_self_loops {
                neighbours[u].push(u);
            }
        } else {
            neighbours[u].push(v);
            neighbours[v].push(u);
        }
    }
    neighbours.par_iter_mut().for_each(|list| {
        list.sort_unstable();
        list.dedup();
    });
    neighbours
}

/// Build `(degrees, oriented)` for exact `O(E^{3/2})` Chiba–Nishizeki triangle counting.
///
/// Each simple undirected edge `{u, v}` is oriented from lower `(degree, id)` to
/// higher `(degree, id)`. Because `sorted_neighbours` produces sorted deduplicated
/// lists, every `oriented[u]` is already sorted ascending and deduplicated.
pub(crate) fn oriented_simple_adjacency(
    n_nodes: usize,
    edges: &[(usize, usize)],
) -> (Vec<usize>, Vec<Vec<usize>>) {
    let adj = sorted_neighbours(n_nodes, edges, true);
    let degrees: Vec<usize> = adj.iter().map(Vec::len).collect();
    let oriented: Vec<Vec<usize>> = (0..n_nodes)
        .into_par_iter()
        .map(|u| {
            let key_u = (degrees[u], u);
            adj[u]
                .iter()
                .copied()
                .filter(|&v| key_u < (degrees[v], v))
                .collect()
        })
        .collect();
    (degrees, oriented)
}

/// Count elements common to two sorted deduplicated slices in `O(min(|a|, |b|) log max)`.
#[inline]
pub(crate) fn sorted_intersection_count(a: &[usize], b: &[usize]) -> usize {
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    small
        .iter()
        .filter(|w| large.binary_search(w).is_ok())
        .count()
}

#[cfg(test)]
mod tests {
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn counts_above_u32_max_stay_exact() {
        let count: usize = (1 << 32) + 1;
        assert_eq!(
            super::count_to_f64(count).to_bits(),
            4_294_967_297.0_f64.to_bits()
        );
    }
}
