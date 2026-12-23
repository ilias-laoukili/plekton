// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Degree-aware selection with a per-node minimum-edge guarantee.

use super::cmp_score_desc;

/// Select edges keeping each node's top `min_per_node` incident edges, then
/// filling the remaining budget from the global score ranking.
///
/// Phase 1 guarantees every node with degree `≥ 1` keeps at least
/// `min(min_per_node, degree)` of its highest-scoring incident edges — so no
/// node that had an edge is left without one. Phase 2 tops the selection up to
/// `num_keep` from the global descending ranking. If the guarantee phase alone
/// already meets or exceeds `num_keep`, all guaranteed edges are kept (the
/// result may then hold slightly more than `num_keep` edges — leaving no node
/// isolated takes precedence over the budget). Like [`crate::Guard::Isolates`],
/// this does not keep the graph connected.
pub fn select(
    n_nodes: usize,
    edges: &[(usize, usize)],
    scores: &[f64],
    num_keep: usize,
    min_per_node: usize,
) -> Vec<bool> {
    let n_edges = edges.len();
    if num_keep >= n_edges {
        return vec![true; n_edges];
    }
    let mut mask = vec![false; n_edges];

    // Phase 1 — guarantee the top `min_per_node` incident edges of each node.
    if min_per_node > 0 {
        let mut incident: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
        for (edge_index, &(u, v)) in edges.iter().enumerate() {
            incident[u].push(edge_index);
            if v != u {
                incident[v].push(edge_index);
            }
        }

        for edges_of_node in &mut incident {
            if edges_of_node.is_empty() {
                continue;
            }
            let keep = min_per_node.min(edges_of_node.len());
            if keep < edges_of_node.len() {
                edges_of_node.select_nth_unstable_by(keep - 1, |&a, &b| {
                    let a_loop = edges[a].0 == edges[a].1;
                    let b_loop = edges[b].0 == edges[b].1;
                    a_loop
                        .cmp(&b_loop)
                        .then_with(|| cmp_score_desc(scores[a], scores[b]))
                        .then(a.cmp(&b))
                });
            }
            for &edge_index in &edges_of_node[..keep] {
                mask[edge_index] = true;
            }
        }
    }

    // Phase 2 — fill the remaining budget from unselected edges in O(E) time.
    let kept = mask.iter().filter(|&&m| m).count();
    if kept < num_keep {
        let need = num_keep - kept;
        let mut remaining: Vec<usize> = (0..n_edges).filter(|&i| !mask[i]).collect();
        if need < remaining.len() {
            remaining.select_nth_unstable_by(need - 1, |&a, &b| {
                cmp_score_desc(scores[a], scores[b]).then(a.cmp(&b))
            });
        }
        for &edge_index in remaining.iter().take(need) {
            mask[edge_index] = true;
        }
    }

    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase1_ranks_real_edges_ahead_of_self_loops_and_phase2_fills_budget() {
        // Node 0 has self-loop (0, 0) with higher score and real edge (0, 1) with lower score.
        let edges = [(0, 0), (0, 1), (1, 2), (2, 3), (3, 1)];
        let scores = [10.0, 0.1, 0.5, 0.9, 0.8];
        let mask = select(4, &edges, &scores, 3, 1);
        assert!(
            !mask[0],
            "phase 1 must prefer real edge (0, 1) over self-loop"
        );
        assert!(mask[1], "node 0 must keep its real edge (0, 1)");
        assert!(mask[3], "node 3/2 must keep highest edge (2, 3)");
        assert_eq!(mask.iter().filter(|&&m| m).count(), 3);
    }

    #[test]
    fn phase2_respects_budget_and_handles_full_or_zero_keep() {
        let edges = [(0, 1), (1, 2), (2, 3), (3, 0)];
        let scores = [0.2, 0.9, 0.1, 0.7];
        assert_eq!(select(4, &edges, &scores, 4, 1), vec![true; 4]);
        assert_eq!(
            select(4, &edges, &scores, 2, 0),
            vec![false, true, false, true]
        );
    }
}
