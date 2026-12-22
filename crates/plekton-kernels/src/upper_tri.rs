// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified upper-triangle pair encoding and binary-search decoding.
//!
//! Proven in `crates/plekton-verus/src/upper_tri.rs` to form an exact bijection
//! between `{0, ..., N*(N-1)/2 - 1}` and `{(r, c) | 0 <= r < c < N}` for all `N >= 2`.

/// Encode `(row, col)` with `0 <= row < col < matrix_size` to its flat upper-triangle index.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    reason = "guarded by idx <= u64::MAX as u128; proven in plekton-verus"
)]
pub const fn encode_upper_tri(row: usize, col: usize, matrix_size: usize) -> Option<u64> {
    if matrix_size < 2 || row >= col || col >= matrix_size {
        return None;
    }
    let n = matrix_size as u128;
    let r = row as u128;
    let c = col as u128;
    let base = (r * (2 * n - 1 - r)) / 2;
    let idx = base + (c - r - 1);
    if idx <= u64::MAX as u128 {
        Some(idx as u64)
    } else {
        None
    }
}

/// Map a flat upper-triangle index `flat_idx` to `(row, col)` with `0 <= row < col < matrix_size`.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::manual_div_ceil,
    reason = "lo < col < matrix_size <= usize::MAX and integer midpoint match crates/plekton-verus/src/upper_tri.rs"
)]
pub const fn decode_upper_tri(flat_idx: u64, matrix_size: usize) -> Option<(usize, usize)> {
    if matrix_size < 2 {
        return None;
    }
    let n = matrix_size as u128;
    let total = (n * (n - 1)) / 2;
    let k = flat_idx as u128;
    if k >= total {
        return None;
    }

    let mut lo: u128 = 0;
    let mut hi: u128 = n - 2;
    while lo < hi {
        let mid = lo + (hi - lo + 1) / 2;
        let cm = (mid * (2 * n - 1 - mid)) / 2;
        if cm <= k {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }

    let base = (lo * (2 * n - 1 - lo)) / 2;
    let col_offset = k - base;
    let col = lo + 1 + col_offset;
    Some((lo as usize, col as usize))
}

#[cfg(test)]
#[allow(clippy::expect_used, reason = "unit test assertions")]
mod tests {
    use super::*;

    #[test]
    fn upper_tri_bijection_small_sizes() {
        assert_eq!(decode_upper_tri(0, 0), None);
        assert_eq!(decode_upper_tri(0, 1), None);
        assert_eq!(encode_upper_tri(0, 0, 2), None);
        for n in 2..=12 {
            let total = (n * (n - 1) / 2) as u64;
            for k in 0..total {
                let (r, c) = decode_upper_tri(k, n).expect("in-range index");
                assert!(r < c && c < n);
                assert_eq!(encode_upper_tri(r, c, n), Some(k));
            }
            assert_eq!(decode_upper_tri(total, n), None);
        }
    }
}
