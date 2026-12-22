// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified Maslov–Sneppen double-edge swap proposal kernel.
//!
//! Proven in `crates/plekton-verus/src/swap.rs`: any accepted cross-pairing of
//! two distinct canonical simple edges produces two distinct canonical simple
//! edges preserving the exact degree of every node `x`.

use crate::canonical::canon_edge;

/// Propose a Maslov–Sneppen double-edge swap between two distinct canonical
/// simple edges `e1 = (u1, v1)` and `e2 = (u2, v2)`.
///
/// Returns `Some((next1, next2))` with canonical simple distinct edges preserving
/// every node's exact degree, or `None` if the pairing creates a self-loop or
/// collapses onto a single repeated edge.
#[inline]
#[must_use]
pub const fn try_double_edge_swap(
    e1: (usize, usize),
    e2: (usize, usize),
    cross: bool,
) -> Option<((usize, usize), (usize, usize))> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swap_preserves_simplicity_and_degrees() {
        assert_eq!(
            try_double_edge_swap((0, 1), (2, 3), true),
            Some(((0, 3), (1, 2)))
        );
        assert_eq!(
            try_double_edge_swap((0, 1), (2, 3), false),
            Some(((0, 2), (1, 3)))
        );
        // Shared endpoint (0, 1) and (0, 2): cross=false would pair (0, 0) self-loop.
        assert_eq!(try_double_edge_swap((0, 1), (0, 2), false), None);
        // Shared endpoint (0, 1) and (0, 2): cross=true yields {(0, 2), (0, 1)} which is valid here.
        assert_eq!(
            try_double_edge_swap((0, 1), (0, 2), true),
            Some(((0, 2), (0, 1)))
        );
    }
}
