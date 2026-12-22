// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified undirected edge canonicalisation and simple-edge validation.

/// Canonicalise an undirected edge pair `(u, v)` as `(min(u, v), max(u, v))`.
#[inline]
#[must_use]
pub const fn canon_edge(u: usize, v: usize) -> (usize, usize) {
    if u < v {
        (u, v)
    } else {
        (v, u)
    }
}

/// Return `true` if and only if `(u, v)` is a valid simple-graph edge over `0..n_nodes`.
#[inline]
#[must_use]
pub const fn is_valid_simple_edge(n_nodes: usize, u: usize, v: usize) -> bool {
    u < n_nodes && v < n_nodes && u != v
}

/// Validate and canonicalise a simple undirected edge over `0..n_nodes`.
#[inline]
#[must_use]
pub const fn canon_simple_edge(n_nodes: usize, u: usize, v: usize) -> Option<(usize, usize)> {
    if is_valid_simple_edge(n_nodes, u, v) {
        Some(canon_edge(u, v))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_invariants() {
        assert_eq!(canon_edge(5, 2), (2, 5));
        assert_eq!(canon_edge(2, 5), (2, 5));
        assert_eq!(canon_simple_edge(6, 5, 2), Some((2, 5)));
        assert_eq!(canon_simple_edge(6, 3, 3), None);
        assert_eq!(canon_simple_edge(5, 5, 2), None);
    }
}
