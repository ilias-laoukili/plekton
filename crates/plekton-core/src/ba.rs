// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Barabási–Albert preferential-attachment backbone generator.

use std::collections::HashSet;

use rand::Rng;

use crate::{
    sampling::{check_size, edge_homophily, seeded_rng},
    types::SbmCoreResult,
    SynthGraphError,
};

// Barabási–Albert core

fn validate_ba_params(
    n_nodes: usize,
    m: usize,
    m0: usize,
    n_communities: usize,
) -> Result<(), SynthGraphError> {
    if n_nodes == 0 {
        return Err(SynthGraphError::InvalidParameter(
            "n_nodes must be > 0".into(),
        ));
    }
    check_size("n_nodes", n_nodes)?;
    if m == 0 {
        return Err(SynthGraphError::InvalidParameter("m must be ≥ 1".into()));
    }
    if m0 < m {
        return Err(SynthGraphError::InvalidParameter(format!(
            "m0 ({m0}) must be ≥ m ({m})"
        )));
    }
    if m0 >= n_nodes {
        return Err(SynthGraphError::InvalidParameter(format!(
            "m0 ({m0}) must be < n_nodes ({n_nodes})"
        )));
    }
    if n_communities == 0 {
        return Err(SynthGraphError::InvalidParameter(
            "n_communities must be > 0".into(),
        ));
    }
    if n_communities > n_nodes {
        return Err(SynthGraphError::InvalidParameter(format!(
            "n_communities ({n_communities}) must be ≤ n_nodes ({n_nodes})"
        )));
    }
    Ok(())
}

/// Generates a Barabási–Albert preferential-attachment graph.
///
/// `m`: edges added per new node (≥ 1).
/// `m0`: initial clique size (≥ m, < `n_nodes`). A one-node seed (`m0 = 1`,
/// hence `m = 1`) has no edge to attach to, so node 1 joins node 0 and growth
/// continues from node 2: with `m = 1` the result is a tree on all `n_nodes`.
/// Community labels are assigned sequentially: `label[i] = i * n_communities / n_nodes`.
///
/// # Errors
/// Returns [`SynthGraphError`] if the parameters are invalid (e.g. `m0 < m`,
/// `m0 >= n_nodes`, or `m == 0`).
pub fn generate_ba_core(
    n_nodes: usize,
    m: usize,
    m0: usize,
    n_communities: usize,
    seed: Option<u64>,
) -> Result<SbmCoreResult, SynthGraphError> {
    validate_ba_params(n_nodes, m, m0, n_communities)?;

    let mut rng = seeded_rng(seed);

    let (first_grown_node, seed_degree, seed_edges) = if m0 == 1 {
        (2, 1, 1usize)
    } else {
        let clique = m0
            .checked_mul(m0 - 1)
            .ok_or_else(|| SynthGraphError::GenerationFailed("BA seed clique overflows".into()))?;
        (m0, m0 - 1, clique / 2)
    };
    let total_edges = (n_nodes - first_grown_node)
        .checked_mul(m)
        .and_then(|g| seed_edges.checked_add(g))
        .ok_or_else(|| SynthGraphError::GenerationFailed("BA edge count overflows".into()))?;
    if total_edges > crate::sampling::MAX_GENERATED_EDGES {
        return Err(SynthGraphError::InvalidParameter(format!(
            "projected BA edge count ({total_edges}) exceeds MAX_GENERATED_EDGES ({})",
            crate::sampling::MAX_GENERATED_EDGES
        )));
    }
    let total_stubs = total_edges
        .checked_mul(2)
        .ok_or_else(|| SynthGraphError::GenerationFailed("BA stub count overflows".into()))?;

    let mut edges: Vec<(i64, i64)> = Vec::new();
    edges.try_reserve(total_edges).map_err(|_| {
        SynthGraphError::GenerationFailed(format!("cannot allocate {total_edges} BA edges"))
    })?;

    // Seed clique on the first `m0` nodes — every pair is connected.
    for seed_node in 0..m0 {
        for other_seed_node in (seed_node + 1)..m0 {
            edges.push((
                i64::try_from(seed_node).unwrap_or(i64::MAX),
                i64::try_from(other_seed_node).unwrap_or(i64::MAX),
            ));
        }
    }
    if m0 == 1 {
        edges.push((0, 1));
    }

    // Preferential-attachment "stubs" — each node appears `deg(node)` times.
    // The pool is never empty from here on: the seed has at least one edge.
    let mut stubs: Vec<usize> = Vec::new();
    stubs.try_reserve(total_stubs).map_err(|_| {
        SynthGraphError::GenerationFailed(format!("cannot allocate {total_stubs} BA stubs"))
    })?;
    for seed_node in 0..first_grown_node {
        stubs.extend(std::iter::repeat_n(seed_node, seed_degree));
    }

    let mut chosen_neighbours: Vec<usize> = Vec::with_capacity(m);
    let mut chosen_neighbour_set: HashSet<usize> = HashSet::with_capacity(m);
    let max_attempts = (m * 20).max(100);

    // Grow the graph one node at a time.
    for new_node in first_grown_node..n_nodes {
        chosen_neighbours.clear();
        chosen_neighbour_set.clear();
        let mut attempts = 0usize;
        while chosen_neighbours.len() < m && attempts < max_attempts {
            attempts += 1;
            let candidate_node = stubs[rng.gen_range(0..stubs.len())];
            if chosen_neighbour_set.insert(candidate_node) {
                chosen_neighbours.push(candidate_node);
            }
        }

        for &existing_node in &chosen_neighbours {
            // `stubs` only holds nodes `< new_node`, so `(existing_node, new_node)` is canonical.
            edges.push((
                i64::try_from(existing_node).unwrap_or(i64::MAX),
                i64::try_from(new_node).unwrap_or(i64::MAX),
            ));
            stubs.push(existing_node);
            stubs.push(new_node);
        }
    }

    // Sequential community labels — block-of-N/K layout.
    let labels: Vec<usize> = (0..n_nodes)
        .map(|node_idx| node_idx * n_communities / n_nodes)
        .collect();

    let effective_h = edge_homophily(&edges, &labels)?;

    Ok(SbmCoreResult {
        canonical_edges: edges,
        labels,
        effective_h,
        n_nodes,
    })
}
