// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified Maslov–Sneppen double-edge swap proposal kernel.
//!
//! Proves that any accepted cross-pairing of two distinct canonical simple edges
//! produces two distinct canonical simple edges (no self-loops, no duplicate pair)
//! while preserving the exact degree contribution of every node `x`.

use vstd::prelude::*;
use crate::canonical::canon_edge;

verus! {

pub open spec fn pair_deg(e1: (usize, usize), e2: (usize, usize), x: usize) -> int {
    (if e1.0 == x { 1int } else { 0int })
        + (if e1.1 == x { 1int } else { 0int })
        + (if e2.0 == x { 1int } else { 0int })
        + (if e2.1 == x { 1int } else { 0int })
}

/// Propose a Maslov–Sneppen double-edge swap between two distinct canonical
/// simple edges `e1 = (u1, v1)` and `e2 = (u2, v2)`.
///
/// Returns `Some((next1, next2))` with canonical simple distinct edges preserving
/// every node's exact degree, or `None` if the pairing creates a self-loop or
/// collapses onto a single repeated edge.
pub fn try_double_edge_swap(
    e1: (usize, usize),
    e2: (usize, usize),
    cross: bool,
) -> (res: Option<((usize, usize), (usize, usize))>)
    requires
        e1.0 < e1.1,
        e2.0 < e2.1,
        e1 != e2,
    ensures
        match res {
            Some(pair) => {
                let (n1, n2) = pair;
                n1.0 < n1.1
                    && n2.0 < n2.1
                    && n1 != n2
                    && (forall|x: usize| pair_deg(n1, n2, x) == pair_deg(e1, e2, x))
            }
            None => true,
        },
{
    let (u1, v1) = e1;
    let (u2, v2) = e2;
    let (p1a, p1b, p2a, p2b) = if cross {
        (u1, v2, u2, v1)
    } else {
        (u1, u2, v1, v2)
    };
    if p1a == p1b || p2a == p2b {
        return None;
    }
    let next1 = canon_edge(p1a, p1b);
    let next2 = canon_edge(p2a, p2b);
    if next1.0 == next2.0 && next1.1 == next2.1 {
        return None;
    }
    Some((next1, next2))
}

} // verus!
