// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified Disjoint-Set (Union-Find) for `Guard::Forest`.
//!
//! Proves acyclicity, termination under path halving, exact component-partition
//! preservation under `find`, exact component merging and `n_components` accounting
//! under `union`, and absence of panics or integer overflows for all `N`.

use vstd::prelude::*;

verus! {

pub struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<usize>,
    components: usize,
}

pub open spec fn count_roots_prefix(parent: Seq<usize>, k: int) -> int
    decreases k,
{
    if k <= 0 {
        0
    } else {
        count_roots_prefix(parent, k - 1)
            + (if (parent[k - 1] as int) == k - 1 { 1int } else { 0int })
    }
}

proof fn lemma_count_roots_bounds(parent: Seq<usize>, k: int)
    requires
        0 <= k <= parent.len(),
    ensures
        0 <= count_roots_prefix(parent, k) <= k,
    decreases k,
{
    if k > 0 {
        lemma_count_roots_bounds(parent, k - 1);
    }
}

proof fn lemma_count_roots_has_root(parent: Seq<usize>, k: int, r: int)
    requires
        0 <= r < k <= parent.len(),
        (parent[r] as int) == r,
    ensures
        count_roots_prefix(parent, k) >= 1,
    decreases k,
{
    if r == k - 1 {
        lemma_count_roots_bounds(parent, k - 1);
    } else {
        lemma_count_roots_has_root(parent, k - 1, r);
    }
}

proof fn lemma_count_roots_two_distinct(parent: Seq<usize>, k: int, r1: int, r2: int)
    requires
        0 <= r1 < k <= parent.len(),
        0 <= r2 < k <= parent.len(),
        r1 != r2,
        (parent[r1] as int) == r1,
        (parent[r2] as int) == r2,
    ensures
        count_roots_prefix(parent, k) >= 2,
    decreases k,
{
    if r1 == k - 1 {
        lemma_count_roots_has_root(parent, k - 1, r2);
    } else if r2 == k - 1 {
        lemma_count_roots_has_root(parent, k - 1, r1);
    } else {
        lemma_count_roots_two_distinct(parent, k - 1, r1, r2);
    }
}

proof fn lemma_count_roots_update_nonroot(parent: Seq<usize>, k: int, idx: int, new_p: usize)
    requires
        0 <= idx < parent.len(),
        0 <= k <= parent.len(),
        (parent[idx] as int) != idx,
        (new_p as int) != idx,
    ensures
        count_roots_prefix(parent.update(idx, new_p), k) == count_roots_prefix(parent, k),
    decreases k,
{
    if k > 0 {
        lemma_count_roots_update_nonroot(parent, k - 1, idx, new_p);
    }
}

proof fn lemma_count_roots_merge_root(parent: Seq<usize>, k: int, idx: int, new_p: usize)
    requires
        0 <= idx < parent.len(),
        0 <= k <= parent.len(),
        (parent[idx] as int) == idx,
        (new_p as int) != idx,
    ensures
        count_roots_prefix(parent.update(idx, new_p), k)
            == count_roots_prefix(parent, k) - (if idx < k { 1int } else { 0int }),
    decreases k,
{
    if k > 0 {
        lemma_count_roots_merge_root(parent, k - 1, idx, new_p);
    }
}

proof fn lemma_count_roots_identity(parent: Seq<usize>, k: int)
    requires
        0 <= k <= parent.len(),
        forall|i: int| 0 <= i < k ==> (parent[i] as int) == i,
    ensures
        count_roots_prefix(parent, k) == k,
    decreases k,
{
    if k > 0 {
        lemma_count_roots_identity(parent, k - 1);
    }
}

impl DisjointSet {
    pub closed spec fn len_spec(&self) -> int {
        self.parent@.len() as int
    }

    pub closed spec fn components_spec(&self) -> int {
        self.components as int
    }

    pub closed spec fn is_root(&self, x: int) -> bool {
        0 <= x < self.parent@.len() && (self.parent@[x] as int) == x
    }

    pub closed spec fn wf(&self) -> bool {
        let n = self.parent@.len();
        self.rank@.len() == n
            && (self.components as int) == count_roots_prefix(self.parent@, n as int)
            && (forall|i: int| 0 <= i < n ==> (self.parent@[i] as int) < n)
            && (forall|i: int| 0 <= i < n ==> (self.rank@[i] as int) <= (n as int) - (self.components as int))
            && (forall|i: int| 0 <= i < n ==> (
                (self.parent@[i] as int) == i
                    || self.rank@[i] < self.rank@[self.parent@[i] as int]
            ))
    }

    pub open spec fn root_of_helper(parent: Seq<usize>, rank: Seq<usize>, n: int, x: int) -> int
        decreases (if 0 <= x < n && rank.len() == n && (rank[x] as int) <= n {
            n - (rank[x] as int)
        } else {
            0int
        }),
    {
        if 0 <= x < n && parent.len() == n && rank.len() == n
            && (parent[x] as int) < n
            && (parent[x] as int) != x
            && (rank[x] as int) < (rank[parent[x] as int] as int)
            && (rank[parent[x] as int] as int) <= n
        {
            Self::root_of_helper(parent, rank, n, parent[x] as int)
        } else {
            x
        }
    }

    pub closed spec fn root_of(&self, x: int) -> int {
        Self::root_of_helper(self.parent@, self.rank@, self.parent@.len() as int, x)
    }

    proof fn lemma_root_is_fixed(&self, x: int)
        requires
            self.wf(),
            0 <= x < self.len_spec(),
        ensures
            0 <= self.root_of(x) < self.len_spec(),
            (self.parent@[self.root_of(x)] as int) == self.root_of(x),
            self.rank@[x] <= self.rank@[self.root_of(x)],
        decreases self.len_spec() - (self.rank@[x] as int),
    {
        let p = self.parent@[x] as int;
        if p != x {
            self.lemma_root_is_fixed(p);
        }
    }

    proof fn lemma_root_of_path_compress(
        parent: Seq<usize>,
        rank: Seq<usize>,
        n: int,
        x: int,
        grand: usize,
        y: int,
    )
        requires
            parent.len() == n,
            rank.len() == n,
            0 <= x < n,
            0 <= y < n,
            (parent[x] as int) < n,
            (parent[x] as int) != x,
            (grand as int) == (parent[parent[x] as int] as int),
            forall|i: int| 0 <= i < n ==> (parent[i] as int) < n,
            forall|i: int| 0 <= i < n ==> (rank[i] as int) <= n,
            forall|i: int| 0 <= i < n ==> (
                (parent[i] as int) == i || rank[i] < rank[parent[i] as int]
            ),
        ensures
            Self::root_of_helper(parent.update(x, grand), rank, n, y)
                == Self::root_of_helper(parent, rank, n, y),
        decreases n - (rank[y] as int),
    {
        let p2 = parent.update(x, grand);
        if y == x {
            let px = parent[x] as int;
            assert(rank[x] < rank[px]);
            if grand as int != px {
                assert(rank[px] < rank[grand as int]);
            }
            assert(rank[x] < rank[grand as int]);
            assert((grand as int) != x);
            assert(p2[x] == grand);
            Self::lemma_root_of_path_compress(parent, rank, n, x, grand, grand as int);
            assert(Self::root_of_helper(p2, rank, n, x)
                == Self::root_of_helper(p2, rank, n, grand as int));
            assert(Self::root_of_helper(parent, rank, n, x)
                == Self::root_of_helper(parent, rank, n, px));
            assert(Self::root_of_helper(parent, rank, n, px)
                == Self::root_of_helper(parent, rank, n, grand as int));
        } else {
            let py = parent[y] as int;
            assert(p2[y] == parent[y]);
            if py != y {
                assert(rank[y] < rank[py]);
                Self::lemma_root_of_path_compress(parent, rank, n, x, grand, py);
            }
        }
    }

    proof fn lemma_root_after_merge(
        parent: Seq<usize>,
        rank: Seq<usize>,
        new_rank: Seq<usize>,
        n: int,
        child_root: int,
        new_root: usize,
        y: int,
    )
        requires
            parent.len() == n,
            rank.len() == n,
            new_rank.len() == n,
            0 <= child_root < n,
            0 <= new_root < n,
            0 <= y < n,
            child_root != new_root as int,
            (parent[child_root] as int) == child_root,
            (parent[new_root as int] as int) == new_root as int,
            forall|i: int| 0 <= i < n ==> (parent[i] as int) < n,
            forall|i: int| 0 <= i < n ==> (rank[i] as int) <= n,
            forall|i: int| 0 <= i < n ==> (new_rank[i] as int) <= n,
            forall|i: int| 0 <= i < n ==> (
                (parent[i] as int) == i || rank[i] < rank[parent[i] as int]
            ),
            forall|i: int| 0 <= i < n && i != new_root as int ==> new_rank[i] == rank[i],
            rank[new_root as int] <= new_rank[new_root as int],
            new_rank[child_root] < new_rank[new_root as int],
        ensures
            Self::root_of_helper(parent.update(child_root, new_root), new_rank, n, y)
                == (if Self::root_of_helper(parent, rank, n, y) == child_root {
                    new_root as int
                } else {
                    Self::root_of_helper(parent, rank, n, y)
                }),
        decreases n - (rank[y] as int),
    {
        let p2 = parent.update(child_root, new_root);
        let py = parent[y] as int;
        if y == child_root {
            assert(p2[child_root] == new_root);
            assert(p2[new_root as int] == new_root);
            assert(Self::root_of_helper(p2, new_rank, n, new_root as int) == new_root as int);
            assert(Self::root_of_helper(p2, new_rank, n, child_root) == new_root as int);
        } else if py == y {
            assert(p2[y] == y);
        } else {
            assert(y != new_root as int);
            assert(p2[y] == parent[y]);
            assert(rank[y] < rank[py]);
            assert(new_rank[y] == rank[y]);
            assert(rank[py] <= new_rank[py]);
            assert(new_rank[y] < new_rank[py]);
            Self::lemma_root_after_merge(parent, rank, new_rank, n, child_root, new_root, py);
        }
    }

    /// Create a disjoint-set forest over `0..n` with `n` singleton components.
    pub fn new(n: usize) -> (ds: Self)
        ensures
            ds.wf(),
            ds.len_spec() == n as int,
            ds.components_spec() == n as int,
            forall|i: int| 0 <= i < n as int ==> ds.root_of(i) == i,
    {
        let mut parent: Vec<usize> = Vec::new();
        let mut rank: Vec<usize> = Vec::new();
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n,
                parent@.len() == i,
                rank@.len() == i,
                forall|j: int| 0 <= j < i as int ==> (parent@[j] as int) == j,
                forall|j: int| 0 <= j < i as int ==> rank@[j] == 0usize,
            decreases n - i,
        {
            parent.push(i);
            rank.push(0);
            i = i + 1;
        }
        proof {
            lemma_count_roots_identity(parent@, n as int);
        }
        DisjointSet {
            parent,
            rank,
            components: n,
        }
    }

    /// Number of elements in the forest.
    pub fn len(&self) -> (res: usize)
        ensures
            res as int == self.len_spec(),
    {
        self.parent.len()
    }

    /// Whether the forest is empty.
    pub fn is_empty(&self) -> (res: bool)
        ensures
            res <==> self.len_spec() == 0,
    {
        self.parent.len() == 0
    }

    /// Current number of disjoint connected components.
    pub fn n_components(&self) -> (res: usize)
        ensures
            res as int == self.components_spec(),
    {
        self.components
    }

    /// Find the representative root of `x` using path halving, preserving all
    /// connected components and component count.
    pub fn find(&mut self, x: usize) -> (root: usize)
        requires
            old(self).wf(),
            (x as int) < old(self).len_spec(),
        ensures
            final(self).wf(),
            final(self).len_spec() == old(self).len_spec(),
            final(self).components_spec() == old(self).components_spec(),
            (root as int) < final(self).len_spec(),
            final(self).is_root(root as int),
            (root as int) == old(self).root_of(x as int),
            forall|i: int| 0 <= i < final(self).len_spec()
                ==> final(self).root_of(i) == old(self).root_of(i),
    {
        let mut cur = x;
        while self.parent[cur] != cur
            invariant
                self.wf(),
                self.len_spec() == old(self).len_spec(),
                self.components_spec() == old(self).components_spec(),
                (cur as int) < self.len_spec(),
                self.root_of(cur as int) == old(self).root_of(x as int),
                forall|i: int| 0 <= i < self.len_spec() ==> self.root_of(i) == old(self).root_of(i),
            decreases self.len_spec() - (self.rank@[cur as int] as int),
        {
            let p = self.parent[cur];
            let grand = self.parent[p];
            let ghost prev_parent = self.parent@;
            proof {
                assert(self.rank@[cur as int] < self.rank@[p as int]);
                if grand != p {
                    assert(self.rank@[p as int] < self.rank@[grand as int]);
                }
                assert(self.rank@[cur as int] < self.rank@[grand as int]);
                assert(grand != cur);
                lemma_count_roots_update_nonroot(
                    prev_parent,
                    self.parent@.len() as int,
                    cur as int,
                    grand,
                );
            }
            self.parent.set(cur, grand);
            proof {
                assert forall|i: int| 0 <= i < self.len_spec()
                    implies self.root_of(i) == old(self).root_of(i) by {
                    Self::lemma_root_of_path_compress(
                        prev_parent,
                        self.rank@,
                        self.parent@.len() as int,
                        cur as int,
                        grand,
                        i,
                    );
                };
            }
            cur = grand;
        }
        cur
    }

    /// Merge the components containing `a` and `b`.
    ///
    /// Returns `true` if and only if `a` and `b` belonged to distinct components
    /// prior to the call (in which case `n_components` decreases by `1`).
    pub fn union(&mut self, a: usize, b: usize) -> (merged: bool)
        requires
            old(self).wf(),
            (a as int) < old(self).len_spec(),
            (b as int) < old(self).len_spec(),
        ensures
            final(self).wf(),
            final(self).len_spec() == old(self).len_spec(),
            merged <==> old(self).root_of(a as int) != old(self).root_of(b as int),
            final(self).root_of(a as int) == final(self).root_of(b as int),
            final(self).components_spec() == (if merged {
                old(self).components_spec() - 1
            } else {
                old(self).components_spec()
            }),
            final(self).components_spec() >= 1,
            forall|i: int| 0 <= i < final(self).len_spec() ==> (
                if old(self).root_of(i) == old(self).root_of(a as int)
                    || old(self).root_of(i) == old(self).root_of(b as int)
                {
                    final(self).root_of(i) == final(self).root_of(a as int)
                } else {
                    final(self).root_of(i) == old(self).root_of(i)
                }
            ),
    {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            proof {
                self.lemma_root_is_fixed(ra as int);
                lemma_count_roots_has_root(
                    self.parent@,
                    self.parent@.len() as int,
                    ra as int,
                );
            }
            return false;
        }

        let ghost prev_parent = self.parent@;
        let ghost prev_rank = self.rank@;
        let ghost n = self.parent@.len() as int;

        proof {
            self.lemma_root_is_fixed(ra as int);
            self.lemma_root_is_fixed(rb as int);
            lemma_count_roots_two_distinct(prev_parent, n, ra as int, rb as int);
            assert(self.components >= 2);
        }

        if self.rank[ra] < self.rank[rb] {
            proof {
                lemma_count_roots_merge_root(prev_parent, n, ra as int, rb);
            }
            self.parent.set(ra, rb);
            proof {
                assert forall|i: int| 0 <= i < n implies (
                    if old(self).root_of(i) == old(self).root_of(a as int)
                        || old(self).root_of(i) == old(self).root_of(b as int)
                    {
                        self.root_of(i) == rb as int
                    } else {
                        self.root_of(i) == old(self).root_of(i)
                    }
                ) by {
                    Self::lemma_root_after_merge(
                        prev_parent,
                        prev_rank,
                        self.rank@,
                        n,
                        ra as int,
                        rb,
                        i,
                    );
                };
            }
        } else {
            proof {
                lemma_count_roots_merge_root(prev_parent, n, rb as int, ra);
                assert(n == (self.parent.len() as int));
                assert((self.rank@[ra as int] as int) <= n - (self.components as int));
                assert((self.rank@[ra as int] as int) + 1 <= usize::MAX as int);
            }
            if self.rank[ra] == self.rank[rb] {
                let next_rank = self.rank[ra] + 1;
                self.rank.set(ra, next_rank);
            }
            self.parent.set(rb, ra);
            proof {
                assert forall|i: int| 0 <= i < n implies (
                    if old(self).root_of(i) == old(self).root_of(a as int)
                        || old(self).root_of(i) == old(self).root_of(b as int)
                    {
                        self.root_of(i) == ra as int
                    } else {
                        self.root_of(i) == old(self).root_of(i)
                    }
                ) by {
                    Self::lemma_root_after_merge(
                        prev_parent,
                        prev_rank,
                        self.rank@,
                        n,
                        rb as int,
                        ra,
                        i,
                    );
                };
            }
        }
        self.components = self.components - 1;
        true
    }
}

} // verus!
