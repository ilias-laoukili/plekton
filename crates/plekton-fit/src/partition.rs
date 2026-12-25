// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! The partition — the one input to a blockmodel fit that is a decision rather
//! than a measurement.
//!
//! Every number a blockmodel produces is conditional on which nodes were called
//! one block. Two partitions of the same graph give two different mixing
//! matrices, both correct, answering different questions. So the partition is
//! never defaulted here and never inferred from the absence of an argument: it
//! is a value the caller constructs, and it says where it came from.

use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// A detection algorithm and the parameters it actually has.
///
/// An enum rather than a bag of `Option`s so that no algorithm has to declare a
/// parameter it does not possess. Label propagation has no resolution knob;
/// recording `resolution: 1.0` for it would put a number in a passport that
/// means nothing, and a declaration that can only be satisfied by inventing a
/// value produces invented values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Detection {
    /// Asynchronous label propagation (Raghavan et al. 2007): every node adopts
    /// the label most common among its neighbours, in a seeded node order, until
    /// no node changes or the round budget is spent.
    LabelPropagation {
        /// The seed that fixed the node visiting order.
        seed: u64,
        /// Rounds actually run.
        rounds_used: usize,
        /// Whether a full round passed with no node changing label. **A partition
        /// that did not converge is still a partition**, and it is reported as
        /// such rather than retried silently or raised as an error.
        converged: bool,
    },
}

impl Detection {
    /// The algorithm's name, for a passport that has to say what ran.
    #[must_use]
    pub const fn algorithm(&self) -> &'static str {
        match *self {
            Self::LabelPropagation { .. } => "label_propagation",
        }
    }
}

/// Where the blocks came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Partition {
    /// An attribute the source declared — subnet, role, protocol group.
    ///
    /// This arm claims nothing about community structure. It is the entity kind
    /// the data already carried, and a mixing matrix over it answers "how do
    /// these declared groups talk to each other", not "which hosts form a
    /// cluster".
    Declared {
        /// The attribute the labels were read from, named so a reader of the
        /// passport can tell which question the fit answered.
        attribute: String,
        /// Block index per node, indexed by node id.
        labels: Vec<usize>,
    },
    /// Found in the graph itself.
    Detected {
        /// The algorithm and its parameters.
        detection: Detection,
        /// Block index per node, indexed by node id.
        labels: Vec<usize>,
    },
}

impl Partition {
    /// Block index per node.
    #[must_use]
    pub fn labels(&self) -> &[usize] {
        match self {
            Self::Declared { labels, .. } | Self::Detected { labels, .. } => labels,
        }
    }

    /// The number of blocks, i.e. one more than the largest label.
    #[must_use]
    pub fn n_blocks(&self) -> usize {
        self.labels()
            .iter()
            .copied()
            .max()
            .map_or(0, |max| max.saturating_add(1))
    }

    /// A one-word provenance for the passport: `declared` or `detected`.
    #[must_use]
    pub const fn provenance(&self) -> &'static str {
        match *self {
            Self::Declared { .. } => "declared",
            Self::Detected { .. } => "detected",
        }
    }
}

/// Rewrites arbitrary label values to a dense `0..K` range, preserving the order
/// in which the labels are first seen so the result is deterministic.
#[must_use]
pub fn compact(raw: &[usize]) -> Vec<usize> {
    let mut seen: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    raw.iter()
        .map(|&label| {
            let next = seen.len();
            *seen.entry(label).or_insert(next)
        })
        .collect()
}

/// Undirected adjacency list for community detectors (skips self-loops and out-of-range ids,
/// sorted and deduplicated so detectors are invariant to edge order and symmetric pairs).
pub(crate) fn undirected_adjacency(edges: &[(usize, usize)], n_nodes: usize) -> Vec<Vec<usize>> {
    let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for &(source, target) in edges {
        if source < n_nodes && target < n_nodes && source != target {
            adjacency[source].push(target);
            adjacency[target].push(source);
        }
    }
    for nbrs in &mut adjacency {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    adjacency
}

/// Detects blocks by asynchronous label propagation.
///
/// Near-linear per round, which is why it is here first: it is the cheapest
/// thing that can be wrong in an interesting way, and a fit whose partition
/// nobody trusts is a fit nobody can read.
///
/// Determinism: the node visiting order is drawn once per round from a
/// `ChaCha8Rng` seeded with `seed`, and ties between equally-frequent neighbour
/// labels go to the smallest label id. Two runs with the same seed and the same
/// edge list give the same partition (pinned by `tests/determinism_golden.rs`).
///
/// Isolated nodes share a single dedicated block (distinct from every connected
/// component's block) so sparse graphs with thousands of degree-0 nodes do not
/// blow up the `K×K` mixing-matrix budget.
#[must_use]
pub fn detect_label_propagation(
    edges: &[(usize, usize)],
    n_nodes: usize,
    seed: u64,
    max_rounds: usize,
) -> Partition {
    let adjacency = undirected_adjacency(edges, n_nodes);

    // Every isolated node gets the shared sentinel `n_nodes` (outside `0..n_nodes`)
    // before `compact`, so connected nodes keep `0..n_nodes` untouched while all
    // degree-0 nodes collapse into one honest empty-edge block.
    let mut labels: Vec<usize> = (0..n_nodes)
        .map(|node| {
            if adjacency[node].is_empty() {
                n_nodes
            } else {
                node
            }
        })
        .collect();
    let mut order: Vec<usize> = (0..n_nodes).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut rounds_used = 0;
    let mut converged = false;

    let mut neighbour_labels: Vec<usize> = Vec::new();
    for _ in (0..max_rounds).take_while(|_| !crate::stop::raised()) {
        order.shuffle(&mut rng);
        rounds_used += 1;
        let mut changed = false;
        for &node in &order {
            if adjacency[node].is_empty() {
                continue;
            }
            neighbour_labels.clear();
            neighbour_labels.extend(adjacency[node].iter().map(|&neighbour| labels[neighbour]));
            neighbour_labels.sort_unstable();
            // Sorted ascending: counting runs and updating strictly on `count > best_count`
            // breaks ties to the smallest label id in O(d log d).
            let mut best_label = usize::MAX;
            let mut best_count = 0usize;
            let mut run_label = neighbour_labels[0];
            let mut run_count = 0usize;
            for &label in &neighbour_labels {
                if label == run_label {
                    run_count += 1;
                } else {
                    if run_count > best_count {
                        best_count = run_count;
                        best_label = run_label;
                    }
                    run_label = label;
                    run_count = 1;
                }
            }
            if run_count > best_count {
                best_label = run_label;
            }
            if labels[node] != best_label {
                labels[node] = best_label;
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }

    Partition::Detected {
        detection: Detection::LabelPropagation {
            seed,
            rounds_used,
            converged,
        },
        labels: compact(&labels),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{detect_overlapping, fit};

    #[test]
    fn detectors_are_invariant_to_symmetric_duplicates_and_edge_order() {
        let canonical = vec![(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)];
        let symmetric_permuted = vec![
            (5, 4),
            (4, 5),
            (3, 5),
            (5, 3),
            (3, 4),
            (2, 3),
            (3, 2),
            (1, 2),
            (0, 2),
            (2, 0),
            (1, 0),
            (0, 1),
            (0, 0),
        ];
        assert_eq!(
            detect_label_propagation(&canonical, 6, 42, 30),
            detect_label_propagation(&symmetric_permuted, 6, 42, 30)
        );
        assert_eq!(
            detect_overlapping(&canonical, 6, 42, 20, 0.2),
            detect_overlapping(&symmetric_permuted, 6, 42, 20, 0.2)
        );

        // Manually constructed sparse Partition::Detected is compacted by `fit`.
        let sparse = Partition::Detected {
            detection: Detection::LabelPropagation {
                seed: 0,
                rounds_used: 1,
                converged: true,
            },
            labels: vec![0, 5000],
        };
        let Ok(fitted) = fit(&[(0, 1)], 2, sparse) else {
            panic!("sparse Detected partition must compact");
        };
        assert_eq!(fitted.block_sizes, vec![1, 1]);
    }
}
