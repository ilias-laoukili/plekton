// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified overflow-free memory / capacity budget projections.

use vstd::prelude::*;

verus! {

/// Check that the exact mathematical product `a * b` does not exceed `max_total`.
///
/// Returns `Some(a * b)` if and only if `a * b <= max_total` in unbounded integer
/// arithmetic (never wrapping `usize`), and `None` otherwise.
pub fn check_product_budget(a: usize, b: usize, max_total: usize) -> (res: Option<usize>)
    ensures
        match res {
            Some(p) => (a as int) * (b as int) <= (max_total as int)
                && (p as int) == (a as int) * (b as int),
            None => (a as int) * (b as int) > (max_total as int),
        },
{
    match a.checked_mul(b) {
        Some(p) => {
            if p <= max_total {
                Some(p)
            } else {
                None
            }
        }
        None => None,
    }
}

/// Check that `k * k <= max_entries` in unbounded integer arithmetic.
pub fn check_quadratic_budget(k: usize, max_entries: usize) -> (res: Option<usize>)
    ensures
        match res {
            Some(p) => (k as int) * (k as int) <= (max_entries as int)
                && (p as int) == (k as int) * (k as int),
            None => (k as int) * (k as int) > (max_entries as int),
        },
{
    check_product_budget(k, k, max_entries)
}

} // verus!
