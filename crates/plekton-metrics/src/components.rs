// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Connected-component counting via the Verus-verified union-find forest.

/// Count the number of connected components in the graph using the
/// Verus-verified [`plekton_kernels::components::count_components_uf`]
/// disjoint-set forest (union by rank + path halving).
///
/// An isolated node (degree 0) forms its own component. An empty graph
/// (`n_nodes = 0`) has 0 components. A graph with nodes but no edges has
/// `n_nodes` components. Out-of-range endpoints and self-loops are ignored
/// without panicking.
///
/// # Arguments
/// * `n_nodes` – Total number of nodes; node IDs are `0..n_nodes`.
/// * `edges`   – Undirected edge list.
///
/// # Examples
/// ```
/// use plekton_metrics::components::count_components;
///
/// // Triangle: 3 nodes, 3 edges → 1 component
/// assert_eq!(count_components(3, &[(0, 1), (1, 2), (0, 2)]), 1);
///
/// // Two isolated nodes: 2 components
/// assert_eq!(count_components(2, &[]), 2);
/// ```
#[must_use]
pub fn count_components(n_nodes: usize, edges: &[(usize, usize)]) -> usize {
    plekton_kernels::components::count_components_uf(n_nodes, edges)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_isolated_and_cycles() {
        assert_eq!(count_components(0, &[]), 0);
        assert_eq!(count_components(4, &[]), 4);
        assert_eq!(count_components(4, &[(0, 1), (1, 2), (2, 0), (3, 3)]), 2);
        // Out-of-bounds edges are ignored instead of panicking.
        assert_eq!(count_components(2, &[(0, 99)]), 2);
    }
}
