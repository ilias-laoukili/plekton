// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified `Guard::Isolates` edge-restoration kernel.
//!
//! Proven in `crates/plekton-verus/src/isolates.rs`: monotonicity, termination,
//! bounds safety, and zero stranded non-isolated nodes.

/// Restore one incident edge (from `best_incident`) for every node that had an
/// incident edge in `edges` yet zero kept edges in `mask`.
#[allow(
    clippy::ptr_arg,
    reason = "signature matches Verus Vec<bool> specification in crates/plekton-verus/src/isolates.rs"
)]
pub fn apply_isolates_guard(
    n_nodes: usize,
    edges: &[(usize, usize)],
    best_incident: &[Option<usize>],
    mask: &mut Vec<bool>,
) {
    let mut has_kept: Vec<bool> = Vec::new();
    let mut z: usize = 0;
    while z < n_nodes {
        has_kept.push(false);
        z += 1;
    }

    let n_edges = edges.len();
    let mut e_idx: usize = 0;
    while e_idx < n_edges {
        if mask[e_idx] {
            let (u, v) = edges[e_idx];
            has_kept[u] = true;
            has_kept[v] = true;
        }
        e_idx += 1;
    }

    let mut node: usize = 0;
    while node < n_nodes {
        if !has_kept[node] {
            if let Some(edge_index) = best_incident[node] {
                if !mask[edge_index] {
                    mask[edge_index] = true;
                    let (u, v) = edges[edge_index];
                    has_kept[u] = true;
                    has_kept[v] = true;
                }
            }
        }
        node += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolates_guard_restores_pendant() {
        let edges = [(0, 1), (0, 2), (1, 2), (0, 3)];
        let best = [Some(0), Some(0), Some(1), Some(3)];
        let mut mask = vec![true, true, false, false];
        apply_isolates_guard(4, &edges, &best, &mut mask);
        assert!(mask[0] && mask[1] && mask[3]);
    }
}
