// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified undirected edge canonicalisation and simple-edge validation.

use vstd::prelude::*;

verus! {

pub open spec fn canon_edge_spec(u: usize, v: usize) -> (usize, usize) {
    if u < v {
        (u, v)
    } else {
        (v, u)
    }
}

/// Canonicalise an undirected edge pair `(u, v)` as `(min(u, v), max(u, v))`.
pub fn canon_edge(u: usize, v: usize) -> (res: (usize, usize))
    ensures
        res == canon_edge_spec(u, v),
        res.0 <= res.1,
        (res.0 == u && res.1 == v) || (res.0 == v && res.1 == u),
        u != v ==> res.0 < res.1,
        canon_edge_spec(u, v) == canon_edge_spec(v, u),
        canon_edge_spec(res.0, res.1) == res,
{
    if u < v {
        (u, v)
    } else {
        (v, u)
    }
}

/// Return `true` if and only if `(u, v)` is a valid simple-graph edge over `0..n_nodes`.
pub fn is_valid_simple_edge(n_nodes: usize, u: usize, v: usize) -> (res: bool)
    ensures
        res <==> (u < n_nodes && v < n_nodes && u != v),
{
    u < n_nodes && v < n_nodes && u != v
}

/// Validate and canonicalise a simple undirected edge over `0..n_nodes`.
pub fn canon_simple_edge(n_nodes: usize, u: usize, v: usize) -> (res: Option<(usize, usize)>)
    ensures
        match res {
            Some(pair) => pair.0 < pair.1 && pair.1 < n_nodes
                && ((pair.0 == u && pair.1 == v) || (pair.0 == v && pair.1 == u)),
            None => !(u < n_nodes && v < n_nodes && u != v),
        },
{
    if is_valid_simple_edge(n_nodes, u, v) {
        Some(canon_edge(u, v))
    } else {
        None
    }
}

} // verus!
