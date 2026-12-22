// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified `Guard::Isolates` edge-restoration kernel.
//!
//! Proves monotonicity (previously kept edges stay kept), termination, bounds
//! safety, and the core guard guarantee: every node that had at least one
//! incident edge in the input ends with at least one kept incident edge.

use vstd::prelude::*;

verus! {

pub open spec fn edge_incident(edge: (usize, usize), node: usize) -> bool {
    edge.0 == node || edge.1 == node
}

pub open spec fn node_has_kept_edge(
    edges: Seq<(usize, usize)>,
    mask: Seq<bool>,
    node: usize,
) -> bool {
    exists|e: int| 0 <= e < edges.len() && mask[e] && edge_incident(edges[e], node)
}

/// Restore one incident edge (from `best_incident`) for every node that had an
/// incident edge in `edges` yet zero kept edges in `mask`.
pub fn apply_isolates_guard(
    n_nodes: usize,
    edges: &[(usize, usize)],
    best_incident: &[Option<usize>],
    mask: &mut Vec<bool>,
)
    requires
        best_incident@.len() == n_nodes,
        old(mask)@.len() == edges@.len(),
        forall|e: int| 0 <= e < edges@.len()
            ==> edges@[e].0 < n_nodes && edges@[e].1 < n_nodes,
        forall|u: int| 0 <= u < n_nodes ==> match #[trigger] best_incident@[u] {
            Some(idx) => (idx as int) < edges@.len() && edge_incident(edges@[idx as int], u as usize),
            None => true,
        },
        forall|e: int| 0 <= e < edges@.len()
            ==> best_incident@[edges@[e].0 as int].is_some()
                && best_incident@[edges@[e].1 as int].is_some(),
    ensures
        final(mask)@.len() == old(mask)@.len(),
        forall|e: int| 0 <= e < edges@.len() && old(mask)@[e] ==> final(mask)@[e],
        forall|e: int| 0 <= e < edges@.len()
            ==> node_has_kept_edge(edges@, final(mask)@, edges@[e].0)
                && node_has_kept_edge(edges@, final(mask)@, edges@[e].1),
{
    let mut has_kept: Vec<bool> = Vec::new();
    let mut z: usize = 0;
    while z < n_nodes
        invariant
            z <= n_nodes,
            has_kept@.len() == z,
            forall|u: int| 0 <= u < z as int ==> !has_kept@[u],
        decreases n_nodes - z,
    {
        has_kept.push(false);
        z = z + 1;
    }

    let n_edges = edges.len();
    let mut e_idx: usize = 0;
    while e_idx < n_edges
        invariant
            e_idx <= n_edges,
            n_edges == edges@.len(),
            mask@.len() == n_edges,
            mask@ == old(mask)@,
            has_kept@.len() == n_nodes,
            forall|e: int| 0 <= e < n_edges
                ==> edges@[e].0 < n_nodes && edges@[e].1 < n_nodes,
            forall|u: int| 0 <= u < n_nodes && has_kept@[u]
                ==> node_has_kept_edge(edges@, mask@, u as usize),
        decreases n_edges - e_idx,
    {
        if mask[e_idx] {
            let (u, v) = edges[e_idx];
            has_kept.set(u, true);
            has_kept.set(v, true);
            proof {
                assert(edge_incident(edges@[e_idx as int], u));
                assert(edge_incident(edges@[e_idx as int], v));
            }
        }
        e_idx = e_idx + 1;
    }

    let mut node: usize = 0;
    while node < n_nodes
        invariant
            node <= n_nodes,
            n_edges == edges@.len(),
            old(mask)@.len() == n_edges,
            mask@.len() == n_edges,
            has_kept@.len() == n_nodes,
            best_incident@.len() == n_nodes,
            forall|e: int| 0 <= e < n_edges
                ==> edges@[e].0 < n_nodes && edges@[e].1 < n_nodes,
            forall|u: int| 0 <= u < n_nodes ==> match #[trigger] best_incident@[u] {
                Some(idx) => (idx as int) < n_edges && edge_incident(edges@[idx as int], u as usize),
                None => true,
            },
            forall|e: int| 0 <= e < n_edges && old(mask)@[e] ==> mask@[e],
            forall|u: int| 0 <= u < n_nodes && has_kept@[u]
                ==> node_has_kept_edge(edges@, mask@, u as usize),
            forall|u: int| 0 <= u < node as int && best_incident@[u].is_some()
                ==> node_has_kept_edge(edges@, mask@, u as usize),
        decreases n_nodes - node,
    {
        if !has_kept[node] {
            if let Some(edge_index) = best_incident[node] {
                if !mask[edge_index] {
                    let ghost prev_mask = mask@;
                    mask.set(edge_index, true);
                    let (u, v) = edges[edge_index];
                    has_kept.set(u, true);
                    has_kept.set(v, true);
                    proof {
                        assert(mask@[edge_index as int]);
                        assert(edge_incident(edges@[edge_index as int], node));
                        assert(edge_incident(edges@[edge_index as int], u));
                        assert(edge_incident(edges@[edge_index as int], v));
                        assert(node_has_kept_edge(edges@, mask@, node));
                        assert(node_has_kept_edge(edges@, mask@, u));
                        assert(node_has_kept_edge(edges@, mask@, v));
                        assert forall|w: int| 0 <= w < n_nodes && #[trigger] node_has_kept_edge(edges@, prev_mask, w as usize)
                            implies node_has_kept_edge(edges@, mask@, w as usize) by {
                            let e_wit = choose|e: int| 0 <= e < n_edges && prev_mask[e] && edge_incident(edges@[e], w as usize);
                            assert(mask@[e_wit]);
                        };
                    }
                } else {
                    proof {
                        assert(mask@[edge_index as int]);
                        assert(edge_incident(edges@[edge_index as int], node));
                        assert(node_has_kept_edge(edges@, mask@, node));
                    }
                }
            }
        }
        node = node + 1;
    }
}

} // verus!
