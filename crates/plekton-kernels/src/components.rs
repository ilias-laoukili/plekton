// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified connected-component counter built on `DisjointSet`.
//!
//! Proven in `crates/plekton-verus/src/components.rs`: panic-freedom on arbitrary
//! edge slices, exact equivalence-class merging, and component-count bounds.

use crate::union_find::DisjointSet;

/// Build the connected-component disjoint-set forest for `n_nodes` and `edges`,
/// ignoring self-loops and out-of-range endpoints.
#[must_use]
pub fn build_components_uf(n_nodes: usize, edges: &[(usize, usize)]) -> DisjointSet {
    let mut ds = DisjointSet::new(n_nodes);
    let n_edges = edges.len();
    let mut idx: usize = 0;
    while idx < n_edges {
        let (u, v) = edges[idx];
        if u < n_nodes && v < n_nodes && u != v {
            let _merged = ds.union(u, v);
        }
        idx += 1;
    }
    ds
}

/// Count connected components in an undirected graph over `0..n_nodes`.
///
/// Out-of-range endpoints and self-loops are ignored without panicking.
#[must_use]
pub fn count_components_uf(n_nodes: usize, edges: &[(usize, usize)]) -> usize {
    let ds = build_components_uf(n_nodes, edges);
    ds.n_components()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_components_handles_edge_cases() {
        assert_eq!(count_components_uf(0, &[]), 0);
        assert_eq!(count_components_uf(4, &[]), 4);
        assert_eq!(count_components_uf(4, &[(0, 1), (1, 2), (2, 0), (3, 3)]), 2);
        assert_eq!(count_components_uf(2, &[(0, 99)]), 2);
    }
}
