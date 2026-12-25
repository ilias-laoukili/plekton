// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! The **Metric Backbone** — shortest-path-preserving sparsification.
//!
//! Unlike [`Strategy::Threshold`](crate::Strategy), which keeps a raw top-k of
//! similarity scores, the metric backbone keeps an edge `(u, v)` **iff its
//! direct distance is (within a relative `ε` of) the shortest-path distance**
//! between `u` and `v`. Redundant edges — those short-circuited by a strictly
//! shorter multi-hop path — are dropped. The retained set exactly preserves all
//! geodesic distances, and its size is determined by the graph structure, not a
//! target ratio.
//!
//! This is the *metric backbone* of T. Simas, R. B. Correia and L. M. Rocha,
//! "The distance backbone of complex networks", *Journal of Complex Networks*
//! 9(6), cnab021 (2021), <https://doi.org/10.1093/comnet/cnab021>, which builds
//! on the distance closures of T. Simas and L. M. Rocha, "Distance closures on
//! complex networks", *Network Science* 3(2), 227–268 (2015),
//! <https://doi.org/10.1017/nws.2015.11>. It is **not** the same as
//! thresholding raw Jaccard / Adamic-Adar scores. Two steps are required:
//!
//! 1. **Proximity → distance.** Similarity scores must be inverted into a proper
//!    distance so the triangle inequality can prune edges
//!    ([`proximity_backbone`] does both steps).
//! 2. **APSP filter.** Keep `(u, v)` iff `w(u,v) ≤ d_G(u, v) + ε · w(u,v)`,
//!    where `d_G` is the shortest-path distance (Dijkstra from each source).
//!
//! Complexity is `O(n · (m log n))` time — fast on moderate-sized graphs and
//! subgraphs, heavy on very large ones.

use std::{cmp::Ordering, collections::BinaryHeap, sync::atomic::Ordering::Relaxed};

use rayon::prelude::*;

use crate::{SparsifyError, SparsifyResult};

/// Mapping from non-negative similarity scores to edge distances.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProximityTransform {
    /// Linear inversion: `d = 1 − s / s_max` in `[0, 1]` (accepts `s = 0`).
    #[default]
    Linear,
    /// Simas & Rocha (2015) inverse isomorphism on normalised similarities:
    /// `d = (s_max / s) − 1`, at most `f64::MAX`, for `s > 0`, and `+∞` for `s == 0`
    /// (zero proximity carries infinite distance and is excluded from the
    /// finite metric backbone). Rejects negative or non-finite scores.
    Inverse,
}

#[inline]
fn linear_proximity_distance(score: f64, s_max: f64) -> f64 {
    (1.0 - score.max(0.0) / s_max).clamp(0.0, 1.0)
}

/// Convert per-edge similarity scores into distances using the chosen [`ProximityTransform`].
///
/// # Errors
/// - [`SparsifyError::InvalidDistance`] if any score is non-finite, or (for
///   [`ProximityTransform::Inverse`]) if any score is negative.
pub fn proximity_to_distance_with(
    scores: &[f64],
    transform: ProximityTransform,
) -> Result<Vec<f64>, SparsifyError> {
    for &s in scores {
        if !s.is_finite() || (transform == ProximityTransform::Inverse && s < 0.0) {
            return Err(SparsifyError::InvalidDistance(s));
        }
    }
    let s_max = scores.iter().copied().fold(0.0_f64, f64::max);
    if s_max <= 0.0 {
        return Ok(match transform {
            ProximityTransform::Linear => vec![1.0; scores.len()],
            ProximityTransform::Inverse => vec![f64::INFINITY; scores.len()],
        });
    }
    Ok(match transform {
        ProximityTransform::Linear => scores
            .iter()
            .map(|&s| linear_proximity_distance(s, s_max))
            .collect(),
        ProximityTransform::Inverse => scores
            .iter()
            .map(|&s| {
                if s == 0.0 {
                    f64::INFINITY
                } else {
                    ((s_max / s) - 1.0).clamp(0.0, f64::MAX)
                }
            })
            .collect(),
    })
}

/// Convert per-edge similarity (or distance) scores into distances in `[0, 1]`.
///
/// For a **similarity** metric (Jaccard, Adamic-Adar, feature cosine — higher
/// means closer), the distance is `d = 1 − s / s_max`. For a metric that is
/// **already a distance** (e.g. effective resistance — higher means farther),
/// the distance is `d = s / s_max`. When every score is `≤ 0`, all distances
/// are `1.0`.
#[must_use]
pub fn proximity_to_distance(scores: &[f64], is_distance_metric: bool) -> Vec<f64> {
    let s_max = scores
        .iter()
        .copied()
        .filter(|s| s.is_finite())
        .fold(0.0_f64, f64::max);
    if s_max <= 0.0 {
        return vec![1.0; scores.len()];
    }
    scores
        .iter()
        .map(|&s| {
            if !s.is_finite() {
                1.0
            } else if is_distance_metric {
                s.max(0.0) / s_max
            } else {
                linear_proximity_distance(s, s_max)
            }
        })
        .collect()
}

/// Compute the metric backbone of a weighted graph.
///
/// `distances` are per-edge weights aligned with `edges` (for similarity scores, see
/// [`proximity_backbone`]). An edge is kept iff its finite weight `w` is at most
/// `d + epsilon · w`, with `d` the shortest-path distance between its endpoints.
/// `epsilon` is relative, so the unit of the distances does not matter. Self-loops
/// and `+∞`-distance edges (zero proximity under [`ProximityTransform::Inverse`])
/// are always dropped.
///
/// # Errors
/// - [`SparsifyError::LengthMismatch`] if `distances.len() != edges.len()`.
/// - [`SparsifyError::InvalidTolerance`] if `epsilon` is negative or non-finite.
/// - [`SparsifyError::InvalidDistance`] if any entry in `distances` is `NaN` or negative.
pub fn metric_backbone(
    n_nodes: usize,
    edges: &[(usize, usize)],
    distances: &[f64],
    epsilon: f64,
) -> Result<SparsifyResult, SparsifyError> {
    backbone_above(0.0, n_nodes, edges, distances, epsilon)
}

/// [`metric_backbone`] of similarity scores, inverted by `transform`.
///
/// Such a distance carries the rounding of `s / s_max` however small it is itself, so an
/// edge is kept iff `w ≤ d + epsilon · max(w, 1)`.
///
/// # Errors
/// Those of [`proximity_to_distance_with`] and [`metric_backbone`].
pub fn proximity_backbone(
    n_nodes: usize,
    edges: &[(usize, usize)],
    scores: &[f64],
    transform: ProximityTransform,
    epsilon: f64,
) -> Result<SparsifyResult, SparsifyError> {
    let distances = proximity_to_distance_with(scores, transform)?;
    backbone_above(1.0, n_nodes, edges, &distances, epsilon)
}

/// The backbone where `epsilon` is relative to the distance of the edge, or to `unit` when
/// the distance is smaller.
pub(crate) fn backbone_above(
    unit: f64,
    n_nodes: usize,
    edges: &[(usize, usize)],
    distances: &[f64],
    epsilon: f64,
) -> Result<SparsifyResult, SparsifyError> {
    if distances.len() != edges.len() {
        return Err(SparsifyError::LengthMismatch {
            scores: distances.len(),
            edges: edges.len(),
        });
    }
    if !epsilon.is_finite() || epsilon < 0.0 {
        return Err(SparsifyError::InvalidTolerance(epsilon));
    }
    for &weight in distances {
        if weight.is_nan() || weight < 0.0 {
            return Err(SparsifyError::InvalidDistance(weight));
        }
    }
    crate::check_edge_bounds(n_nodes, edges)?;

    // Weighted adjacency for Dijkstra (finite weights only; +∞ edges carry zero proximity).
    let mut adjacency: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_nodes];
    for (edge_index, &(u, v)) in edges.iter().enumerate() {
        let weight = distances[edge_index];
        if u == v || !weight.is_finite() {
            continue;
        }
        adjacency[u].push((v, weight));
        adjacency[v].push((u, weight));
    }

    // Assign each finite edge to its higher-degree endpoint so hubs run one Dijkstra
    // instead of every leaf running its own (e.g., 1 Dijkstra on any star graph).
    let mut edges_of_source: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_nodes];
    for (edge_index, &(u, v)) in edges.iter().enumerate() {
        if u == v || !distances[edge_index].is_finite() {
            continue;
        }
        if adjacency[u].len() >= adjacency[v].len() {
            edges_of_source[u].push((edge_index, v));
        } else {
            edges_of_source[v].push((edge_index, u));
        }
    }

    // For each source with assigned edges, run bounded Dijkstra using a reusable
    // per-thread stamped distance buffer (O(visited) per source instead of O(N)).
    let stop = plekton_metrics::stop::flag();
    let decisions: Vec<(usize, bool)> = (0..n_nodes)
        .into_par_iter()
        .filter(|&source| !edges_of_source[source].is_empty() && !stop.load(Relaxed))
        .map_init(
            || DijkstraScratch::new(n_nodes),
            |scratch, source| {
                let assigned = &edges_of_source[source];
                let max_w = assigned
                    .iter()
                    .map(|&(idx, _)| distances[idx])
                    .fold(0.0_f64, f64::max);
                scratch.run(&adjacency, source, assigned, max_w);
                assigned
                    .iter()
                    .map(|&(edge_index, target)| {
                        let weight = distances[edge_index];
                        let keep =
                            weight <= epsilon.mul_add(weight.max(unit), scratch.dist(target));
                        (edge_index, keep)
                    })
                    .collect::<Vec<_>>()
            },
        )
        .flatten()
        .collect();

    let mut mask = vec![false; edges.len()];
    for (edge_index, keep) in decisions {
        mask[edge_index] = keep;
    }

    let kept_edges = edges
        .iter()
        .zip(&mask)
        .filter_map(|(&edge, &keep)| keep.then_some(edge))
        .collect();

    Ok(SparsifyResult {
        kept_edges,
        kept_mask: mask,
    })
}

/// Reusable per-thread workspace for bounded Dijkstra.
///
/// A generation stamp avoids re-initialising all `n_nodes` entries per source,
/// keeping per-source work `O(visited)` instead of `O(N)`.
struct DijkstraScratch {
    stamps: Vec<u32>,
    dists: Vec<f64>,
    target_stamps: Vec<u32>,
    stamp: u32,
    heap: BinaryHeap<HeapEntry>,
}

impl DijkstraScratch {
    fn new(n_nodes: usize) -> Self {
        Self {
            stamps: vec![0; n_nodes],
            dists: vec![f64::INFINITY; n_nodes],
            target_stamps: vec![0; n_nodes],
            stamp: 0,
            heap: BinaryHeap::new(),
        }
    }

    #[inline]
    fn dist(&self, node: usize) -> f64 {
        if self.stamps[node] == self.stamp {
            self.dists[node]
        } else {
            f64::INFINITY
        }
    }

    fn run(
        &mut self,
        adjacency: &[Vec<(usize, f64)>],
        source: usize,
        targets: &[(usize, usize)],
        limit: f64,
    ) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.stamps.fill(0);
            self.target_stamps.fill(0);
            self.stamp = 1;
        }
        let mut remaining_targets = 0usize;
        for &(_, target) in targets {
            if self.target_stamps[target] != self.stamp {
                self.target_stamps[target] = self.stamp;
                remaining_targets += 1;
            }
        }
        self.heap.clear();
        self.stamps[source] = self.stamp;
        self.dists[source] = 0.0;
        self.heap.push(HeapEntry {
            dist: 0.0,
            node: source,
        });

        while let Some(HeapEntry {
            dist: current,
            node,
        }) = self.heap.pop()
        {
            if current > limit {
                break;
            }
            if current > self.dist(node) {
                continue;
            }
            if self.target_stamps[node] == self.stamp {
                // First pop settles `node` at its exact shortest distance; clear its
                // target stamp so duplicate pops (if any) never double-decrement.
                self.target_stamps[node] = 0;
                remaining_targets -= 1;
                if remaining_targets == 0 {
                    break;
                }
            }
            for &(neighbour, weight) in &adjacency[node] {
                let candidate = current + weight;
                if candidate <= limit && candidate < self.dist(neighbour) {
                    self.stamps[neighbour] = self.stamp;
                    self.dists[neighbour] = candidate;
                    self.heap.push(HeapEntry {
                        dist: candidate,
                        node: neighbour,
                    });
                }
            }
        }
    }
}

/// Min-heap entry for Dijkstra (ordered so the smallest distance pops first).
#[derive(PartialEq)]
struct HeapEntry {
    dist: f64,
    node: usize,
}

impl Eq for HeapEntry {}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse distance order (min-heap); node id breaks ties deterministically.
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| self.node.cmp(&other.node))
    }
}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::float_cmp,
    reason = "unwrap/float compares keep test assertions terse"
)]
mod tests {
    use super::*;

    #[test]
    fn drops_the_redundant_long_edge_of_a_triangle() {
        // Triangle with weights: (0,1)=1, (1,2)=1, (0,2)=3. The direct 0-2 edge
        // (3) is short-circuited by 0-1-2 (2), so it is redundant → dropped.
        let edges = [(0, 1), (0, 2), (1, 2)];
        let distances = [1.0, 3.0, 1.0];
        let result = metric_backbone(3, &edges, &distances, 1e-9).unwrap();
        assert_eq!(result.kept_edges, vec![(0, 1), (1, 2)]);
    }

    #[test]
    fn keeps_all_edges_when_none_are_redundant() {
        // Equal-weight triangle: no shorter alternative path exists.
        let edges = [(0, 1), (0, 2), (1, 2)];
        let distances = [1.0, 1.0, 1.0];
        let result = metric_backbone(3, &edges, &distances, 1e-9).unwrap();
        assert_eq!(result.kept_edges, edges.to_vec());
    }

    #[test]
    fn the_backbone_does_not_depend_on_the_unit_of_the_distances() {
        // An absolute tolerance of 1e-9 kept the redundant edge once distances were near 1e-10.
        let edges = [(0, 1), (0, 2), (1, 2)];
        for unit in [1e-300, 1e-10, 1.0, 1e10] {
            let distances = [1.0, 3.0, 1.0].map(|d| d * unit);
            let result = metric_backbone(3, &edges, &distances, 1e-9).unwrap();
            assert_eq!(result.kept_mask, [true, false, true], "unit {unit:e}");
        }
        // Two equal routes: rounding makes the sum 3e-8 too short, which used to drop the edge.
        let tied = [100_000_000.1, 200_000_000.4, 100_000_000.3];
        let result = metric_backbone(3, &edges, &tied, 1e-9).unwrap();
        assert_eq!(result.kept_mask, [true, true, true]);
    }

    #[test]
    fn similarities_equal_up_to_rounding_are_all_kept() {
        let edges = [(0, 1), (1, 2), (0, 2)];
        let below = 1.0_f64.next_down();
        let scores = [1.0, below, below.next_down()];
        for transform in [ProximityTransform::Linear, ProximityTransform::Inverse] {
            let result = proximity_backbone(3, &edges, &scores, transform, 1e-9).unwrap();
            assert_eq!(result.kept_mask, [true; 3], "{transform:?}");
        }
    }

    #[test]
    fn the_inverse_transform_keeps_a_positive_similarity_finite() {
        // `s_max / s` overflows here, and `+∞` would drop a bridge.
        let distances =
            proximity_to_distance_with(&[1e200, 1e-200], ProximityTransform::Inverse).unwrap();
        assert_eq!(distances, [0.0, f64::MAX]);
        let result = metric_backbone(3, &[(0, 1), (1, 2)], &distances, 1e-9).unwrap();
        assert_eq!(result.kept_mask, [true, true]);
    }

    #[test]
    fn length_mismatch_errors() {
        let err = metric_backbone(3, &[(0, 1), (1, 2)], &[1.0], 0.0).unwrap_err();
        assert_eq!(
            err,
            SparsifyError::LengthMismatch {
                scores: 1,
                edges: 2
            }
        );
    }

    #[test]
    fn proximity_to_distance_inverts_similarity() {
        // s_max = 1.0 → distances are 1 − s.
        let d = proximity_to_distance(&[1.0, 0.0, 0.5], false);
        assert_eq!(d, vec![0.0, 1.0, 0.5]);
        // As a distance metric, distances are s / s_max.
        let d = proximity_to_distance(&[2.0, 0.0, 1.0], true);
        assert_eq!(d, vec![1.0, 0.0, 0.5]);
    }

    #[test]
    fn rejects_negative_or_non_finite_distances_and_epsilon() {
        let edges = [(0, 1), (1, 2)];
        assert!(matches!(
            metric_backbone(3, &edges, &[-1.0, 1.0], 0.0),
            Err(SparsifyError::InvalidDistance(_))
        ));
        assert!(matches!(
            metric_backbone(3, &edges, &[f64::NAN, 1.0], 0.0),
            Err(SparsifyError::InvalidDistance(_))
        ));
        assert!(matches!(
            metric_backbone(3, &edges, &[1.0, 1.0], f64::NAN),
            Err(SparsifyError::InvalidTolerance(_))
        ));
        assert!(matches!(
            metric_backbone(3, &edges, &[1.0, 1.0], -1e-6),
            Err(SparsifyError::InvalidTolerance(_))
        ));
    }

    #[test]
    fn proximity_to_distance_clamps_negative_similarities_into_unit_interval() {
        let d = proximity_to_distance(&[-1.0, 1e-315], false);
        assert_eq!(d, vec![1.0, 0.0]);
        assert!(d.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }

    #[test]
    fn rejects_out_of_range_edges() {
        assert_eq!(
            metric_backbone(2, &[(0, 5)], &[1.0], 0.0),
            Err(SparsifyError::EdgeOutOfRange {
                node: 5,
                n_nodes: 2
            })
        );
    }

    #[test]
    fn proximity_to_distance_with_linear_and_inverse_transforms() {
        let linear =
            proximity_to_distance_with(&[1.0, 0.5, 0.0], ProximityTransform::Linear).unwrap();
        assert_eq!(linear, vec![0.0, 0.5, 1.0]);

        let linear_scaled =
            proximity_to_distance_with(&[4.0, 2.0, 0.0], ProximityTransform::Linear).unwrap();
        assert_eq!(linear_scaled, vec![0.0, 0.5, 1.0]);

        // Finite self-loop is ignored cleanly alongside real edges.
        let with_loop = [(0, 0), (0, 1), (1, 2), (0, 2)];
        let bb_loop = metric_backbone(3, &with_loop, &[0.5, 1.0, 1.0, 5.0], 1e-9).unwrap();
        assert_eq!(bb_loop.kept_mask, vec![false, true, true, false]);

        let inverse =
            proximity_to_distance_with(&[1.0, 0.5, 0.25, 0.0], ProximityTransform::Inverse)
                .unwrap();
        assert_eq!(inverse[..3], [0.0, 1.0, 3.0]);
        assert!(inverse[3].is_infinite() && inverse[3].is_sign_positive());

        let all_zero =
            proximity_to_distance_with(&[0.0, 0.0], ProximityTransform::Inverse).unwrap();
        assert!(all_zero
            .iter()
            .all(|d| d.is_infinite() && d.is_sign_positive()));

        // Zero-proximity edge under inverse transform maps to +∞ and is excluded from backbone.
        let edges = [(0, 1), (1, 2), (0, 2), (2, 3)];
        let bb = metric_backbone(4, &edges, &inverse, 1e-9).unwrap();
        assert_eq!(bb.kept_mask, vec![true, true, false, false]);

        assert!(matches!(
            proximity_to_distance_with(&[1.0, -0.1], ProximityTransform::Inverse),
            Err(SparsifyError::InvalidDistance(_))
        ));
        assert!(matches!(
            proximity_to_distance_with(&[1.0, f64::NAN], ProximityTransform::Linear),
            Err(SparsifyError::InvalidDistance(_))
        ));
    }
}
