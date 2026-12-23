// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Edge-selection operators.
//!
//! Each operator takes per-edge `scores` (and, for [`degree_aware`], the graph
//! structure) plus a target `num_keep`, and returns a boolean keep-mask aligned
//! with the edge list. The [`crate::sparsify`] façade drives them and applies
//! the chosen [`crate::Guard`] afterwards.

pub mod degree_aware;
pub mod sampled;
pub mod threshold;

use std::cmp::Ordering;

/// Descending score order with `NaN` ranked last (never above finite scores).
#[must_use]
pub fn cmp_score_desc(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.total_cmp(&a),
    }
}

/// Ascending score order with `NaN` ranked last (never preferred over finite scores).
#[must_use]
pub fn cmp_score_asc(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.total_cmp(&b),
    }
}
