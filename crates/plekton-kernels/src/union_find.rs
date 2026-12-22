// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified Disjoint-Set (Union-Find) for `Guard::Forest`.
//!
//! Proven in `crates/plekton-verus/src/union_find.rs`: acyclicity, termination under
//! path halving, exact component-partition preservation under `find`, and exact
//! component merging and `n_components` accounting under `union` for all `N`.

/// Disjoint-set forest with union by rank and path halving.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<usize>,
    components: usize,
}

impl DisjointSet {
    /// Create a disjoint-set forest over `0..n` with `n` singleton components.
    #[must_use]
    pub fn new(n: usize) -> Self {
        let mut parent: Vec<usize> = Vec::new();
        let mut rank: Vec<usize> = Vec::new();
        let mut i: usize = 0;
        while i < n {
            parent.push(i);
            rank.push(0);
            i += 1;
        }
        Self {
            parent,
            rank,
            components: n,
        }
    }

    /// Number of elements in the forest.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.parent.len()
    }

    /// Whether the forest is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.parent.len() == 0
    }

    /// Current number of disjoint connected components.
    #[must_use]
    pub const fn n_components(&self) -> usize {
        self.components
    }

    /// Find the representative root of `x` using path halving, preserving all
    /// connected components and component count.
    ///
    /// Caller must ensure `x < self.len()`.
    pub fn find(&mut self, x: usize) -> usize {
        let mut cur = x;
        while self.parent[cur] != cur {
            let p = self.parent[cur];
            let grand = self.parent[p];
            self.parent[cur] = grand;
            cur = grand;
        }
        cur
    }

    /// Merge the components containing `a` and `b`.
    ///
    /// Returns `true` if and only if `a` and `b` belonged to distinct components
    /// prior to the call (in which case `n_components` decreases by `1`).
    ///
    /// Caller must ensure `a < self.len()` and `b < self.len()`.
    pub fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }

        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else {
            if self.rank[ra] == self.rank[rb] {
                let next_rank = self.rank[ra] + 1;
                self.rank[ra] = next_rank;
            }
            self.parent[rb] = ra;
        }
        self.components -= 1;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn union_find_component_accounting() {
        let mut ds = DisjointSet::new(5);
        assert_eq!(ds.len(), 5);
        assert!(!ds.is_empty());
        assert_eq!(ds.n_components(), 5);
        assert!(ds.union(0, 1));
        assert_eq!(ds.n_components(), 4);
        assert!(!ds.union(1, 0));
        assert_eq!(ds.n_components(), 4);
        assert!(ds.union(2, 3));
        assert!(ds.union(1, 3));
        assert_eq!(ds.n_components(), 2);
        assert_eq!(ds.find(0), ds.find(2));
        assert_ne!(ds.find(0), ds.find(4));
    }
}
