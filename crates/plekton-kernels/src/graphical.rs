// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified `O(N)` Erdős–Gallai graphicability test on a descending degree sequence.
//!
//! Proven in `crates/plekton-verus/src/graphical.rs` to return `true` if and only if
//! the textbook Erdős–Gallai theorem holds for all `k in 1..=N`.

/// Exact `O(N)` Erdős–Gallai test on a non-increasing degree sequence `sorted`.
///
/// Caller must pass `sorted` in non-increasing order (`sorted[i] >= sorted[j]`
/// for all `i <= j`).
#[must_use]
#[allow(
    clippy::manual_is_multiple_of,
    reason = "matches Verus integer remainder spec in crates/plekton-verus/src/graphical.rs"
)]
pub fn is_graphical_sorted_desc(sorted: &[usize]) -> bool {
    let n = sorted.len();
    if n == 0 {
        return true;
    }

    let mut sum: u128 = 0;
    let mut idx: usize = 0;
    while idx < n {
        let d = sorted[idx];
        if d >= n {
            return false;
        }
        sum += d as u128;
        idx += 1;
    }

    if sum % 2 != 0 {
        return false;
    }

    let mut suffix: Vec<u128> = Vec::new();
    suffix.push(0u128);
    let mut z: usize = 0;
    while z < n {
        suffix.push(0u128);
        z += 1;
    }

    let mut rev: usize = n;
    while rev > 0 {
        let pos = rev - 1;
        let val = suffix[rev] + (sorted[pos] as u128);
        suffix[pos] = val;
        rev = pos;
    }

    let mut prefix: u128 = 0;
    let mut split: usize = n;
    let mut k_idx: usize = 0;
    while k_idx < n {
        let k = k_idx + 1;
        prefix += sorted[k_idx] as u128;

        while split > 0 && sorted[split - 1] < k {
            split -= 1;
        }

        let ge_count: u128 = if split > k {
            (split - k) as u128
        } else {
            0u128
        };
        let tail_start: usize = if split > k { split } else { k };
        let k_u128 = k as u128;

        let rhs = k_u128 * (k_u128 - 1) + ge_count * k_u128 + suffix[tail_start];
        if prefix > rhs {
            return false;
        }
        k_idx = k;
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erdos_gallai_cases() {
        assert!(is_graphical_sorted_desc(&[]));
        assert!(is_graphical_sorted_desc(&[0]));
        assert!(is_graphical_sorted_desc(&[2, 2, 2]));
        assert!(!is_graphical_sorted_desc(&[3, 3, 1, 1]));
        assert!(!is_graphical_sorted_desc(&[1, 1, 1]));
        assert!(is_graphical_sorted_desc(&[3, 3, 2, 2, 2]));
    }
}
