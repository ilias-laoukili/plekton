// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified `O(E log N)` Havel–Hakimi simple-graph realisation kernel.
//!
//! Uses a binary max-heap ordered by `(residual_degree, Reverse(node_id))` —
//! matching `BinaryHeap<(usize, Reverse<usize>)>` tie-breaking bit-for-bit — and
//! proves for all `N`:
//! 1. Termination and panic/overflow freedom.
//! 2. Every emitted edge `(a, b)` is canonical and simple (`0 <= a < b < N`).
//! 3. Zero duplicate edges globally (`forall i != j => edges[i] != edges[j]`).
//! 4. Exact degree realisation (`forall v < N => edge_degree(edges, v) == degrees[v]`).

use vstd::prelude::*;
use crate::canonical::canon_edge;

verus! {

pub open spec fn higher_priority(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 > b.0 || (a.0 == b.0 && a.1 < b.1)
}

pub open spec fn edge_degree_prefix(edges: Seq<(usize, usize)>, len: int, v: usize) -> int
    decreases len,
{
    if len <= 0 {
        0
    } else {
        let e = edges[len - 1];
        edge_degree_prefix(edges, len - 1, v)
            + (if e.0 == v { 1int } else { 0int })
            + (if e.1 == v { 1int } else { 0int })
    }
}

pub open spec fn edge_degree(edges: Seq<(usize, usize)>, v: usize) -> int {
    edge_degree_prefix(edges, edges.len() as int, v)
}

pub open spec fn heap_nodes_distinct(heap: Seq<(usize, usize)>) -> bool {
    forall|i: int, j: int| 0 <= i < heap.len() && 0 <= j < heap.len() && i != j
        ==> heap[i].1 != heap[j].1
}

pub open spec fn heap_matches_residual(
    heap: Seq<(usize, usize)>,
    residual: Seq<usize>,
    n: int,
) -> bool {
    residual.len() == n
        && heap_nodes_distinct(heap)
        && (forall|i: int| 0 <= i < heap.len()
            ==> (heap[i].1 as int) < n
                && heap[i].0 > 0
                && heap[i].0 == residual[heap[i].1 as int])
        && (forall|v: int| 0 <= v < n && residual[v] > 0
            ==> exists|i: int| 0 <= i < heap.len() && (heap[i].1 as int) == v)
}

pub open spec fn all_edges_simple_and_distinct(
    edges: Seq<(usize, usize)>,
    n: int,
) -> bool {
    (forall|i: int| 0 <= i < edges.len()
        ==> edges[i].0 < edges[i].1 && (edges[i].1 as int) < n)
        && (forall|i: int, j: int| 0 <= i < edges.len() && 0 <= j < edges.len() && i != j
            ==> edges[i] != edges[j])
}

proof fn lemma_edge_degree_push(edges: Seq<(usize, usize)>, e: (usize, usize), v: usize)
    ensures
        edge_degree(edges.push(e), v)
            == edge_degree(edges, v)
                + (if e.0 == v { 1int } else { 0int })
                + (if e.1 == v { 1int } else { 0int }),
{
    let pushed = edges.push(e);
    assert(pushed.len() == edges.len() + 1);
    assert(pushed[edges.len() as int] == e);
    lemma_edge_degree_prefix_eq(pushed, edges, edges.len() as int, v);
}

proof fn lemma_edge_degree_prefix_eq(
    a: Seq<(usize, usize)>,
    b: Seq<(usize, usize)>,
    len: int,
    v: usize,
)
    requires
        0 <= len <= a.len(),
        len <= b.len(),
        forall|i: int| 0 <= i < len ==> a[i] == b[i],
    ensures
        edge_degree_prefix(a, len, v) == edge_degree_prefix(b, len, v),
    decreases len,
{
    if len > 0 {
        lemma_edge_degree_prefix_eq(a, b, len - 1, v);
    }
}

proof fn lemma_swap_preserves_multiset(
    s: Seq<(usize, usize)>,
    i: int,
    j: int,
    residual: Seq<usize>,
    n: int,
)
    requires
        0 <= i < s.len(),
        0 <= j < s.len(),
        heap_matches_residual(s, residual, n),
    ensures
        heap_matches_residual(s.update(i, s[j]).update(j, s[i]), residual, n),
{
    let s2 = s.update(i, s[j]).update(j, s[i]);
    assert forall|v: int| 0 <= v < n && residual[v] > 0
        implies exists|k: int| 0 <= k < s2.len() && (s2[k].1 as int) == v by {
        let old_k = choose|k: int| 0 <= k < s.len() && (s[k].1 as int) == v;
        if old_k == i {
            assert((s2[j].1 as int) == v);
        } else if old_k == j {
            assert((s2[i].1 as int) == v);
        } else {
            assert((s2[old_k].1 as int) == v);
        }
    };
}

fn heap_push(
    heap: &mut Vec<(usize, usize)>,
    item: (usize, usize),
    Ghost(residual): Ghost<Seq<usize>>,
    Ghost(n): Ghost<int>,
)
    requires
        (item.1 as int) < n,
        item.0 > 0,
        residual.len() == n,
        residual[item.1 as int] == 0,
        heap_matches_residual(old(heap)@, residual, n),
    ensures
        final(heap)@.len() == old(heap)@.len() + 1,
        heap_matches_residual(final(heap)@, residual.update(item.1 as int, item.0), n),
{
    let ghost new_res = residual.update(item.1 as int, item.0);
    heap.push(item);
    proof {
        let last = heap@.len() as int - 1;
        assert forall|i: int, j: int| 0 <= i < heap@.len() && 0 <= j < heap@.len() && i != j
            implies heap@[i].1 != heap@[j].1 by {
            if i == last {
                assert(old(heap)@[j].0 == residual[old(heap)@[j].1 as int]);
                assert(old(heap)@[j].1 != item.1);
            } else if j == last {
                assert(old(heap)@[i].0 == residual[old(heap)@[i].1 as int]);
                assert(old(heap)@[i].1 != item.1);
            }
        };
        assert forall|v: int| 0 <= v < n && new_res[v] > 0
            implies exists|k: int| 0 <= k < heap@.len() && (heap@[k].1 as int) == v by {
            if v == item.1 as int {
                assert((heap@[last].1 as int) == v);
            } else {
                let k = choose|k: int| 0 <= k < old(heap)@.len() && (old(heap)@[k].1 as int) == v;
                assert((heap@[k].1 as int) == v);
            }
        };
    }

    let mut idx = heap.len() - 1;
    while idx > 0
        invariant
            idx < heap@.len(),
            heap@.len() == old(heap)@.len() + 1,
            heap_matches_residual(heap@, new_res, n),
        decreases idx,
    {
        let parent = (idx - 1) / 2;
        let cur = heap[idx];
        let par = heap[parent];
        if cur.0 > par.0 || (cur.0 == par.0 && cur.1 < par.1) {
            let ghost prev = heap@;
            heap.set(idx, par);
            heap.set(parent, cur);
            proof {
                assert(heap@ =~= prev.update(idx as int, prev[parent as int]).update(parent as int, prev[idx as int]));
                lemma_swap_preserves_multiset(prev, idx as int, parent as int, new_res, n);
            }
            idx = parent;
        } else {
            break;
        }
    }
}

fn heap_pop(
    heap: &mut Vec<(usize, usize)>,
    Ghost(residual): Ghost<Seq<usize>>,
    Ghost(n): Ghost<int>,
) -> (res: Option<(usize, usize)>)
    requires
        heap_matches_residual(old(heap)@, residual, n),
    ensures
        match res {
            Some(top) => {
                old(heap)@.len() > 0
                    && final(heap)@.len() == old(heap)@.len() - 1
                    && (top.1 as int) < n
                    && top.0 > 0
                    && top.0 == residual[top.1 as int]
                    && heap_matches_residual(final(heap)@, residual.update(top.1 as int, 0usize), n)
            }
            None => {
                old(heap)@.len() == 0
                    && final(heap)@.len() == 0
                    && heap_matches_residual(final(heap)@, residual, n)
            }
        },
{
    let len = heap.len();
    if len == 0 {
        return None;
    }
    let top = heap[0];
    let ghost new_res = residual.update(top.1 as int, 0usize);
    if len == 1 {
        let _ = heap.pop();
        proof {
            assert forall|v: int| 0 <= v < n && new_res[v] > 0
                implies exists|k: int| 0 <= k < heap@.len() && (heap@[k].1 as int) == v by {
                let k = choose|k: int| 0 <= k < old(heap)@.len() && (old(heap)@[k].1 as int) == v;
                assert(k == 0);
                assert(v == top.1 as int);
            };
        }
        return Some(top);
    }

    let last_item = heap[len - 1];
    let _ = heap.pop();
    heap.set(0, last_item);
    proof {
        assert forall|v: int| 0 <= v < n && new_res[v] > 0
            implies exists|k: int| 0 <= k < heap@.len() && (heap@[k].1 as int) == v by {
            let old_k = choose|k: int| 0 <= k < old(heap)@.len() && (old(heap)@[k].1 as int) == v;
            if old_k == len - 1 {
                assert((heap@[0].1 as int) == v);
            } else {
                assert(old_k != 0);
                assert((heap@[old_k].1 as int) == v);
            }
        };
    }

    let new_len = heap.len();
    let mut idx: usize = 0;
    while idx < new_len
        invariant
            idx < new_len,
            new_len == heap@.len(),
            new_len == len - 1,
            heap_matches_residual(heap@, new_res, n),
        decreases new_len - idx,
    {
        if idx > (new_len - 1) / 2 {
            break;
        }
        let left = 2 * idx + 1;
        if left >= new_len {
            break;
        }
        let mut best = idx;
        let best_item = heap[best];
        let left_item = heap[left];
        if left_item.0 > best_item.0 || (left_item.0 == best_item.0 && left_item.1 < best_item.1) {
            best = left;
        }
        let right = left + 1;
        if right < new_len {
            let cur_best = heap[best];
            let right_item = heap[right];
            if right_item.0 > cur_best.0 || (right_item.0 == cur_best.0 && right_item.1 < cur_best.1) {
                best = right;
            }
        }
        if best == idx {
            break;
        }
        let cur = heap[idx];
        let b_item = heap[best];
        let ghost prev = heap@;
        heap.set(idx, b_item);
        heap.set(best, cur);
        proof {
            assert(heap@ =~= prev.update(idx as int, prev[best as int]).update(best as int, prev[idx as int]));
            lemma_swap_preserves_multiset(prev, idx as int, best as int, new_res, n);
        }
        idx = best;
    }

    Some(top)
}

/// Build an exact simple undirected graph realising `degrees` via Havel–Hakimi
/// in `O(E log N)` time, returning `None` if `degrees` is not graphical.
///
/// Proves that whenever `Some(edges)` is returned:
/// - Every edge `(a, b)` satisfies `0 <= a < b < degrees.len()` (canonical, no self-loops).
/// - Every edge in `edges` is globally distinct (no duplicate edges).
/// - For every node `v < degrees.len()`, `edge_degree(edges, v) == degrees[v]`.
pub fn havel_hakimi_realize(degrees: &[usize]) -> (res: Option<Vec<(usize, usize)>>)
    ensures
        match res {
            Some(edges) => {
                all_edges_simple_and_distinct(edges@, degrees@.len() as int)
                    && (forall|v: int| 0 <= v < degrees@.len()
                        ==> edge_degree(edges@, v as usize) == (degrees@[v] as int))
            }
            None => true,
        },
{
    let n = degrees.len();
    let mut heap: Vec<(usize, usize)> = Vec::new();
    let ghost mut residual: Seq<usize> = Seq::new(n as nat, |_i: int| 0usize);

    let mut init_i: usize = 0;
    while init_i < n
        invariant
            init_i <= n,
            n == degrees@.len(),
            residual.len() == n,
            forall|v: int| 0 <= v < init_i as int ==> residual[v] == degrees@[v],
            forall|v: int| init_i as int <= v < n ==> residual[v] == 0usize,
            heap_matches_residual(heap@, residual, n as int),
        decreases n - init_i,
    {
        let d = degrees[init_i];
        if d > 0 {
            heap_push(&mut heap, (d, init_i), Ghost(residual), Ghost(n as int));
            proof {
                residual = residual.update(init_i as int, d);
            }
        }
        init_i = init_i + 1;
    }

    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut targets: Vec<(usize, usize)> = Vec::new();

    while !heap.is_empty()
        invariant
            n == degrees@.len(),
            residual.len() == n,
            heap_matches_residual(heap@, residual, n as int),
            all_edges_simple_and_distinct(edges@, n as int),
            forall|e: int| 0 <= e < edges@.len()
                ==> residual[edges@[e].0 as int] == 0usize
                    || residual[edges@[e].1 as int] == 0usize,
            forall|v: int| 0 <= v < n
                ==> edge_degree(edges@, v as usize) + (residual[v] as int) == (degrees@[v] as int),
        decreases heap@.len(),
    {
        let ghost pre_round_residual = residual;
        let ghost pre_pop_len = heap@.len();
        let popped_u = heap_pop(&mut heap, Ghost(residual), Ghost(n as int));
        let (deg_u, u) = match popped_u {
            Some(p) => p,
            None => return None,
        };
        proof {
            residual = residual.update(u as int, 0usize);
        }

        if deg_u > heap.len() {
            return None;
        }

        targets.clear();
        let mut t_idx: usize = 0;
        while t_idx < deg_u
            invariant
                t_idx <= deg_u,
                deg_u - t_idx <= heap@.len(),
                heap@.len() == pre_pop_len - 1 - t_idx,
                targets@.len() == t_idx,
                n == degrees@.len(),
                residual.len() == n,
                (u as int) < n,
                pre_round_residual.len() == n,
                pre_round_residual[u as int] == deg_u,
                residual[u as int] == 0usize,
                heap_matches_residual(heap@, residual, n as int),
                forall|j: int| 0 <= j < t_idx as int
                    ==> (targets@[j].1 as int) < n
                        && targets@[j].1 != u
                        && targets@[j].0 > 0
                        && targets@[j].0 == pre_round_residual[targets@[j].1 as int]
                        && residual[targets@[j].1 as int] == 0usize,
                forall|j1: int, j2: int| 0 <= j1 < t_idx as int && 0 <= j2 < t_idx as int && j1 != j2
                    ==> targets@[j1].1 != targets@[j2].1,
                forall|v: int| 0 <= v < n && pre_round_residual[v] == 0usize
                    ==> residual[v] == 0usize,
                forall|v: int| 0 <= v < n && residual[v] > 0
                    ==> residual[v] == pre_round_residual[v],
                forall|v: int| 0 <= v < n && v != u as int
                    ==> (residual[v] == pre_round_residual[v]
                        || exists|j: int| 0 <= j < t_idx as int && (targets@[j].1 as int) == v),
            decreases deg_u - t_idx,
        {
            let ghost prev_targets = targets@;
            let ghost prev_res = residual;
            let popped_v = heap_pop(&mut heap, Ghost(residual), Ghost(n as int));
            let (d, v) = match popped_v {
                Some(p) => p,
                None => return None,
            };
            proof {
                assert(v != u);
                assert forall|j: int| 0 <= j < t_idx as int implies targets@[j].1 != v by {
                    assert(residual[targets@[j].1 as int] == 0usize);
                    assert(residual[v as int] == d);
                };
                residual = residual.update(v as int, 0usize);
            }
            targets.push((d, v));
            proof {
                assert forall|w: int| 0 <= w < n && w != u as int
                    implies (residual[w] == pre_round_residual[w]
                        || exists|j: int| 0 <= j < (t_idx as int) + 1 && (targets@[j].1 as int) == w) by {
                    if w == v as int {
                        assert((targets@[t_idx as int].1 as int) == w);
                    } else if prev_res[w] != pre_round_residual[w] {
                        let old_j = choose|j: int| 0 <= j < t_idx as int && (prev_targets[j].1 as int) == w;
                        assert((targets@[old_j].1 as int) == w);
                    }
                };
            }
            t_idx = t_idx + 1;
        }

        let ghost pre_edges_len = edges@.len();
        let mut emit_i: usize = 0;
        while emit_i < deg_u
            invariant
                emit_i <= deg_u,
                heap@.len() <= pre_pop_len - 1 - deg_u + emit_i,
                targets@.len() == deg_u,
                n == degrees@.len(),
                residual.len() == n,
                (u as int) < n,
                pre_round_residual.len() == n,
                pre_round_residual[u as int] == deg_u,
                residual[u as int] == 0usize,
                heap_matches_residual(heap@, residual, n as int),
                all_edges_simple_and_distinct(edges@, n as int),
                edges@.len() == pre_edges_len + emit_i,
                forall|v: int| 0 <= v < n && pre_round_residual[v] == 0usize
                    ==> residual[v] == 0usize,
                forall|e: int| 0 <= e < pre_edges_len
                    ==> pre_round_residual[edges@[e].0 as int] == 0usize
                        || pre_round_residual[edges@[e].1 as int] == 0usize,
                forall|e: int| pre_edges_len <= e < edges@.len()
                    ==> (edges@[e].0 == u || edges@[e].1 == u)
                        && (edges@[e].0 == targets@[e - pre_edges_len].1
                            || edges@[e].1 == targets@[e - pre_edges_len].1),
                forall|j: int| 0 <= j < deg_u as int
                    ==> (targets@[j].1 as int) < n
                        && targets@[j].1 != u
                        && targets@[j].0 > 0
                        && targets@[j].0 == pre_round_residual[targets@[j].1 as int],
                forall|j1: int, j2: int| 0 <= j1 < deg_u as int && 0 <= j2 < deg_u as int && j1 != j2
                    ==> targets@[j1].1 != targets@[j2].1,
                forall|j: int| emit_i as int <= j < deg_u as int
                    ==> residual[targets@[j].1 as int] == 0usize,
                forall|j: int| 0 <= j < emit_i as int
                    ==> (residual[targets@[j].1 as int] as int) == (targets@[j].0 as int) - 1,
                forall|v: int| 0 <= v < n
                    ==> (if v == u as int {
                        edge_degree(edges@, u) + (deg_u as int - emit_i as int) == (degrees@[u as int] as int)
                    } else if exists|j: int| emit_i as int <= j < deg_u as int && (targets@[j].1 as int) == v {
                        edge_degree(edges@, v as usize) + (pre_round_residual[v] as int) == (degrees@[v] as int)
                    } else {
                        edge_degree(edges@, v as usize) + (residual[v] as int) == (degrees@[v] as int)
                    }),
            decreases deg_u - emit_i,
        {
            let (d, v) = targets[emit_i];
            let edge = canon_edge(u, v);
            let ghost prev_edges = edges@;
            let ghost prev_res = residual;
            edges.push(edge);
            proof {
                assert(edge.0 < edge.1 && (edge.1 as int) < n);
                assert forall|e: int| 0 <= e < prev_edges.len() implies prev_edges[e] != edge by {
                    if e < pre_edges_len {
                        assert(pre_round_residual[u as int] > 0);
                        assert(pre_round_residual[v as int] > 0);
                        assert(pre_round_residual[edge.0 as int] > 0 && pre_round_residual[edge.1 as int] > 0);
                    } else {
                        let prev_j = e - pre_edges_len;
                        assert(targets@[prev_j].1 != v);
                    }
                };
                assert forall|w: int| 0 <= w < n implies #[trigger] edge_degree(edges@, w as usize)
                    == edge_degree(prev_edges, w as usize)
                        + (if edge.0 == w as usize { 1int } else { 0int })
                        + (if edge.1 == w as usize { 1int } else { 0int }) by {
                    lemma_edge_degree_push(prev_edges, edge, w as usize);
                };
            }

            if d > 1 {
                let next_d = d - 1;
                heap_push(&mut heap, (next_d, v), Ghost(residual), Ghost(n as int));
                proof {
                    residual = residual.update(v as int, next_d);
                }
            }
            proof {
                assert((residual[v as int] as int) == (d as int) - 1);
                assert forall|w: int| 0 <= w < n
                    implies (if w == u as int {
                        edge_degree(edges@, u) + (deg_u as int - (emit_i as int + 1)) == (degrees@[u as int] as int)
                    } else if exists|j: int| (emit_i as int + 1) <= j < deg_u as int && (targets@[j].1 as int) == w {
                        edge_degree(edges@, w as usize) + (pre_round_residual[w] as int) == (degrees@[w] as int)
                    } else {
                        edge_degree(edges@, w as usize) + (residual[w] as int) == (degrees@[w] as int)
                    }) by {
                    if w == u as int {
                        assert(edge_degree(edges@, u) == edge_degree(prev_edges, u) + 1);
                    } else if w == v as int {
                        assert(targets@[emit_i as int].1 == v);
                        assert(edge_degree(prev_edges, v) + (pre_round_residual[v as int] as int) == (degrees@[v as int] as int));
                        assert(edge_degree(edges@, v) == edge_degree(prev_edges, v) + 1);
                        assert(!(exists|j: int| (emit_i as int + 1) <= j < deg_u as int && (targets@[j].1 as int) == w));
                    } else {
                        assert(edge_degree(edges@, w as usize) == edge_degree(prev_edges, w as usize));
                        assert(residual[w] == prev_res[w]);
                        if exists|j: int| (emit_i as int + 1) <= j < deg_u as int && (targets@[j].1 as int) == w {
                            let j_w = choose|j: int| (emit_i as int + 1) <= j < deg_u as int && (targets@[j].1 as int) == w;
                            assert(emit_i as int <= j_w < deg_u as int && (targets@[j_w].1 as int) == w);
                        } else {
                            assert(!(exists|j: int| emit_i as int <= j < deg_u as int && (targets@[j].1 as int) == w));
                        }
                    }
                };
            }
            emit_i = emit_i + 1;
        }

        proof {
            assert forall|e: int| 0 <= e < edges@.len()
                implies residual[edges@[e].0 as int] == 0usize
                    || residual[edges@[e].1 as int] == 0usize by {
                if e < pre_edges_len {
                    if pre_round_residual[edges@[e].0 as int] == 0usize {
                        assert(residual[edges@[e].0 as int] == 0usize);
                    } else {
                        assert(residual[edges@[e].1 as int] == 0usize);
                    }
                } else {
                    assert(edges@[e].0 == u || edges@[e].1 == u);
                    assert(residual[u as int] == 0usize);
                }
            };
        }
    }

    Some(edges)
}

} // verus!
