// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified `O(E log N)` Havel–Hakimi simple-graph realisation kernel.
//!
//! Proven in `crates/plekton-verus/src/havel_hakimi.rs`: termination, panic/overflow
//! freedom, canonical simple edges (`0 <= a < b < N`), global edge uniqueness (zero
//! duplicates), and exact degree realisation for all `N`.

use crate::canonical::canon_edge;

fn heap_push(heap: &mut Vec<(usize, usize)>, item: (usize, usize)) {
    heap.push(item);

    let mut idx = heap.len() - 1;
    while idx > 0 {
        let parent = (idx - 1) / 2;
        let cur = heap[idx];
        let par = heap[parent];
        if cur.0 > par.0 || (cur.0 == par.0 && cur.1 < par.1) {
            heap[idx] = par;
            heap[parent] = cur;
            idx = parent;
        } else {
            break;
        }
    }
}

fn heap_pop(heap: &mut Vec<(usize, usize)>) -> Option<(usize, usize)> {
    let len = heap.len();
    if len == 0 {
        return None;
    }
    let top = heap[0];
    if len == 1 {
        let _ = heap.pop();
        return Some(top);
    }

    let last_item = heap[len - 1];
    let _ = heap.pop();
    heap[0] = last_item;

    let new_len = heap.len();
    let mut idx: usize = 0;
    while idx < new_len {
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
            if right_item.0 > cur_best.0
                || (right_item.0 == cur_best.0 && right_item.1 < cur_best.1)
            {
                best = right;
            }
        }
        if best == idx {
            break;
        }
        let cur = heap[idx];
        let b_item = heap[best];
        heap[idx] = b_item;
        heap[best] = cur;
        idx = best;
    }

    Some(top)
}

/// Build an exact simple undirected graph realising `degrees` via Havel–Hakimi
/// in `O(E log N)` time, returning `None` if `degrees` is not graphical.
///
/// Ties between equal residual degrees break by smallest node ID, matching
/// `BinaryHeap<(usize, Reverse<usize>)>`.
#[must_use]
#[allow(
    clippy::question_mark,
    clippy::manual_let_else,
    reason = "explicit match matches Verus verification body in crates/plekton-verus/src/havel_hakimi.rs"
)]
pub fn havel_hakimi_realize(degrees: &[usize]) -> Option<Vec<(usize, usize)>> {
    let n = degrees.len();
    let mut heap: Vec<(usize, usize)> = Vec::new();

    let mut init_i: usize = 0;
    while init_i < n {
        let d = degrees[init_i];
        if d > 0 {
            heap_push(&mut heap, (d, init_i));
        }
        init_i += 1;
    }

    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut targets: Vec<(usize, usize)> = Vec::new();

    while !heap.is_empty() {
        let popped_u = heap_pop(&mut heap);
        let (deg_u, u) = match popped_u {
            Some(p) => p,
            None => return None,
        };

        if deg_u > heap.len() {
            return None;
        }

        targets.clear();
        let mut t_idx: usize = 0;
        while t_idx < deg_u {
            let popped_v = heap_pop(&mut heap);
            let (d, v) = match popped_v {
                Some(p) => p,
                None => return None,
            };
            targets.push((d, v));
            t_idx += 1;
        }

        let mut emit_i: usize = 0;
        while emit_i < deg_u {
            let (d, v) = targets[emit_i];
            let edge = canon_edge(u, v);
            edges.push(edge);

            if d > 1 {
                let next_d = d - 1;
                heap_push(&mut heap, (next_d, v));
            }
            emit_i += 1;
        }
    }

    Some(edges)
}

#[cfg(test)]
#[allow(clippy::expect_used, reason = "unit test assertions")]
mod tests {
    use super::*;

    #[test]
    fn havel_hakimi_exact_degrees_and_tiebreak() {
        let degs = [3, 3, 2, 2, 2];
        let edges = havel_hakimi_realize(&degs).expect("graphical");
        let mut actual = vec![0usize; degs.len()];
        for &(u, v) in &edges {
            assert!(u < v && v < degs.len());
            actual[u] += 1;
            actual[v] += 1;
        }
        assert_eq!(actual, degs);
        assert_eq!(havel_hakimi_realize(&[3, 3, 1, 1]), None);
    }
}
