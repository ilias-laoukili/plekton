// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Connected-component counting via iterative BFS.

/// Count the number of connected components in the graph using iterative BFS.
///
/// An isolated node (degree 0) forms its own component. An empty graph
/// (`n_nodes = 0`) has 0 components. A graph with nodes but no edges has
/// `n_nodes` components.
///
/// This implementation uses a `Vec<bool>` visited flag array rather than a
/// `HashSet<usize>`, which is more cache-friendly for dense node-ID spaces.
///
/// # Arguments
/// * `n_nodes` – Total number of nodes; node IDs are `0..n_nodes`.
/// * `edges`   – Canonical edge list; each pair satisfies `source < target`.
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
    if n_nodes == 0 {
        return 0;
    }

    let mut parent: Vec<usize> = (0..n_nodes).collect();
    let mut components = n_nodes;

    for &(source, target) in edges {
        if source >= n_nodes || target >= n_nodes || source == target {
            continue;
        }
        let root_a = find(&mut parent, source);
        let root_b = find(&mut parent, target);
        if root_a != root_b {
            parent[root_a] = root_b;
            components -= 1;
        }
    }

    components
}

const fn find(parent: &mut [usize], mut node: usize) -> usize {
    while parent[node] != node {
        parent[node] = parent[parent[node]];
        node = parent[node];
    }
    node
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
