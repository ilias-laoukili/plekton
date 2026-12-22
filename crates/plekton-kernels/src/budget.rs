// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified overflow-free memory / capacity budget projections.

/// Check that the exact mathematical product `a * b` does not exceed `max_total`.
///
/// Returns `Some(a * b)` if and only if `a * b <= max_total` in unbounded integer
/// arithmetic (never wrapping `usize`), and `None` otherwise.
#[must_use]
pub const fn check_product_budget(a: usize, b: usize, max_total: usize) -> Option<usize> {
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
#[must_use]
pub const fn check_quadratic_budget(k: usize, max_entries: usize) -> Option<usize> {
    check_product_budget(k, k, max_entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_exact_and_overflow_safe() {
        assert_eq!(check_product_budget(10, 20, 200), Some(200));
        assert_eq!(check_product_budget(10, 20, 199), None);
        assert_eq!(check_product_budget(usize::MAX, 2, usize::MAX), None);
        assert_eq!(check_quadratic_budget(2_000, 4_000_000), Some(4_000_000));
        assert_eq!(check_quadratic_budget(2_001, 4_000_000), None);
        assert_eq!(check_quadratic_budget(usize::MAX, usize::MAX), None);
    }
}
