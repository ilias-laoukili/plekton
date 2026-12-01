// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Hard top-k / bottom-k threshold selection.

use std::cmp::Ordering;

use super::cmp_score_asc;

/// Keep exactly `num_keep` edges by score.
///
/// When `keep_lowest` is `false`, the `num_keep` highest-scoring edges are kept;
/// when `true`, the `num_keep` lowest-scoring edges are kept. `NaN` scores are
/// always ranked below finite scores so they are never preferred over them.
/// If `num_keep >= scores.len()` every edge is kept.
pub fn select(scores: &[f64], num_keep: usize, keep_lowest: bool) -> Vec<bool> {
    let n_edges = scores.len();
    if num_keep == 0 {
        return vec![false; n_edges];
    }
    if num_keep >= n_edges {
        return vec![true; n_edges];
    }

    let mut order: Vec<usize> = (0..n_edges).collect();
    let selected = if keep_lowest {
        order.select_nth_unstable_by(num_keep - 1, |&a, &b| {
            cmp_score_asc(scores[a], scores[b]).then(a.cmp(&b))
        });
        &order[..num_keep]
    } else {
        // Ascending order with NaN first so the highest-scoring tail never picks NaN
        // over finite scores while preserving historical tie-breaking on finite ties.
        let split = n_edges - num_keep;
        order.select_nth_unstable_by(split, |&a, &b| {
            let score_ord = match (scores[a].is_nan(), scores[b].is_nan()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                (false, false) => scores[a].total_cmp(&scores[b]),
            };
            score_ord.then(a.cmp(&b))
        });
        &order[split..]
    };

    let mut mask = vec![false; n_edges];
    for &edge_index in selected {
        mask[edge_index] = true;
    }
    mask
}
