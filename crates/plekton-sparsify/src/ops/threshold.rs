// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Hard top-k / bottom-k threshold selection.

use super::{cmp_score_asc, cmp_score_desc};

/// Keep exactly `num_keep` edges by score.
///
/// When `keep_lowest` is `false`, the `num_keep` highest-scoring edges are kept;
/// when `true`, the `num_keep` lowest-scoring edges are kept. Ties between equal
/// scores break by ascending edge index in both modes, and `NaN` scores are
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
    if keep_lowest {
        order.select_nth_unstable_by(num_keep - 1, |&a, &b| {
            cmp_score_asc(scores[a], scores[b]).then(a.cmp(&b))
        });
    } else {
        order.select_nth_unstable_by(num_keep - 1, |&a, &b| {
            cmp_score_desc(scores[a], scores[b]).then(a.cmp(&b))
        });
    }

    let mut mask = vec![false; n_edges];
    for &edge_index in &order[..num_keep] {
        mask[edge_index] = true;
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_break_by_ascending_edge_index_and_nan_ranks_last() {
        let tied = [1.0, 1.0, 1.0, 1.0];
        assert_eq!(select(&tied, 2, false), vec![true, true, false, false]);
        assert_eq!(select(&tied, 2, true), vec![true, true, false, false]);

        let with_nan = [f64::NAN, 0.5, f64::NAN, 0.5];
        assert_eq!(select(&with_nan, 2, false), vec![false, true, false, true]);
        assert_eq!(select(&with_nan, 2, true), vec![false, true, false, true]);
    }

    #[test]
    fn zeros_of_either_sign_are_tied() {
        assert_eq!(select(&[-0.0, 0.0], 1, false), vec![true, false]);
        assert_eq!(select(&[0.0, -0.0], 1, true), vec![true, false]);
    }
}
