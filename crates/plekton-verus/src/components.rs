// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified connected-component counter built on `DisjointSet`.
//!
//! Proves panic-freedom on arbitrary (including out-of-bounds or self-loop) edge
//! slices, exact component merging of every valid edge, and component-count bounds.

use vstd::prelude::*;
use crate::union_find::DisjointSet;

verus! {

/// Build the connected-component disjoint-set forest for `n_nodes` and `edges`,
/// ignoring self-loops and out-of-range endpoints.
pub fn build_components_uf(n_nodes: usize, edges: &[(usize, usize)]) -> (ds: DisjointSet)
    ensures
        ds.wf(),
        ds.len_spec() == n_nodes as int,
        n_nodes == 0 ==> ds.components_spec() == 0,
        n_nodes > 0 ==> 1 <= ds.components_spec() <= n_nodes as int,
        edges@.len() == 0 ==> ds.components_spec() == n_nodes as int,
        forall|e: int| 0 <= e < edges@.len()
            && edges@[e].0 < n_nodes
            && edges@[e].1 < n_nodes
            ==> ds.root_of(edges@[e].0 as int) == ds.root_of(edges@[e].1 as int),
{
    let mut ds = DisjointSet::new(n_nodes);
    let n_edges = edges.len();
    let mut idx: usize = 0;
    while idx < n_edges
        invariant
            idx <= n_edges,
            n_edges == edges@.len(),
            ds.wf(),
            ds.len_spec() == n_nodes as int,
            n_nodes == 0 ==> ds.components_spec() == 0,
            n_nodes > 0 ==> 1 <= ds.components_spec() <= n_nodes as int,
            idx == 0 ==> ds.components_spec() == n_nodes as int,
            forall|e: int| 0 <= e < idx as int
                && edges@[e].0 < n_nodes
                && edges@[e].1 < n_nodes
                ==> ds.root_of(edges@[e].0 as int) == ds.root_of(edges@[e].1 as int),
        decreases n_edges - idx,
    {
        let (u, v) = edges[idx];
        if u < n_nodes && v < n_nodes && u != v {
            let ghost prev_ds = ds;
            let _merged = ds.union(u, v);
            proof {
                assert forall|e: int| 0 <= e < idx as int
                    && edges@[e].0 < n_nodes
                    && edges@[e].1 < n_nodes
                    implies ds.root_of(edges@[e].0 as int) == ds.root_of(edges@[e].1 as int) by {
                    let a = edges@[e].0 as int;
                    let b = edges@[e].1 as int;
                    assert(prev_ds.root_of(a) == prev_ds.root_of(b));
                };
            }
        }
        idx = idx + 1;
    }
    ds
}

/// Count connected components in an undirected graph over `0..n_nodes`.
///
/// Out-of-range endpoints and self-loops are ignored without panicking.
pub fn count_components_uf(n_nodes: usize, edges: &[(usize, usize)]) -> (res: usize)
    ensures
        n_nodes == 0 ==> res == 0,
        n_nodes > 0 ==> 1 <= res <= n_nodes,
        edges@.len() == 0 ==> res == n_nodes,
{
    let ds = build_components_uf(n_nodes, edges);
    ds.n_components()
}

} // verus!
