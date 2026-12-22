// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified upper-triangle pair encoding and binary-search decoding.
//!
//! Proves that `encode_upper_tri` and `decode_upper_tri` form an exact bijection
//! between `{0, ..., N*(N-1)/2 - 1}` and `{(r, c) | 0 <= r < c < N}` for all `N >= 2`,
//! with zero overflow and guaranteed termination.

use vstd::prelude::*;

verus! {

pub open spec fn tri_pairs(n: int) -> int {
    n * (n - 1) / 2
}

pub open spec fn cumul_spec(row: int, n: int) -> int {
    row * (2 * n - 1 - row) / 2
}

pub open spec fn encode_spec(row: int, col: int, n: int) -> int {
    cumul_spec(row, n) + (col - row - 1)
}

proof fn lemma_even_product_half(r: int, n: int)
    requires
        0 <= r <= n,
    ensures
        (r * (2 * n - 1 - r)) % 2 == 0,
{
    if r % 2 == 0 {
        let q = r / 2;
        assert(r == 2 * q);
        assert(r * (2 * n - 1 - r) == 2 * (q * (2 * n - 1 - r))) by (nonlinear_arith)
            requires r == 2 * q;
    } else {
        let m = 2 * n - 1 - r;
        assert(m % 2 == 0);
        let q = m / 2;
        assert(m == 2 * q);
        assert(r * m == 2 * (r * q)) by (nonlinear_arith)
            requires m == 2 * q;
    }
}

proof fn lemma_cumul_step(r: int, n: int)
    requires
        0 <= r < n,
    ensures
        cumul_spec(r + 1, n) == cumul_spec(r, n) + (n - 1 - r),
{
    lemma_even_product_half(r, n);
    lemma_even_product_half(r + 1, n);
    let a = r * (2 * n - 1 - r);
    let b = (r + 1) * (2 * n - 1 - (r + 1));
    assert(b == a + 2 * (n - 1 - r)) by (nonlinear_arith)
        requires a == r * (2 * n - 1 - r), b == (r + 1) * (2 * n - 1 - (r + 1));
}

proof fn lemma_cumul_at_end(n: int)
    requires
        n >= 2,
    ensures
        cumul_spec(n - 1, n) == tri_pairs(n),
{
    assert((n - 1) * (2 * n - 1 - (n - 1)) == n * (n - 1)) by (nonlinear_arith);
}

proof fn lemma_cumul_monotone(r1: int, r2: int, n: int)
    requires
        0 <= r1 <= r2 <= n - 1,
        n >= 2,
    ensures
        cumul_spec(r1, n) <= cumul_spec(r2, n),
    decreases r2 - r1,
{
    if r1 < r2 {
        lemma_cumul_step(r1, n);
        lemma_cumul_monotone(r1 + 1, r2, n);
    }
}

proof fn lemma_cumul_strict_monotone(r1: int, r2: int, n: int)
    requires
        0 <= r1 < r2 <= n - 1,
        n >= 2,
    ensures
        cumul_spec(r1, n) < cumul_spec(r2, n),
    decreases r2 - r1,
{
    lemma_cumul_step(r1, n);
    if r1 + 1 < r2 {
        lemma_cumul_strict_monotone(r1 + 1, r2, n);
    }
}

proof fn lemma_cumul_u128_no_overflow(r: int, n: int)
    requires
        2 <= n <= usize::MAX as int,
        0 <= r <= n - 1,
    ensures
        0 <= 2 * n - 1 - r,
        0 <= r * (2 * n - 1 - r) <= n * (n - 1),
        n * (n - 1) <= u128::MAX as int,
{
    assert(n <= u64::MAX as int);
    assert(r * (2 * n - 1 - r) <= n * (n - 1)) by (nonlinear_arith)
        requires 0 <= r <= n - 1;
    assert(n * (n - 1) <= (u64::MAX as int) * (u64::MAX as int)) by (nonlinear_arith)
        requires 2 <= n <= u64::MAX as int;
}

/// Injectivity of the upper-triangle encoding for all `N >= 2`.
pub proof fn lemma_encode_injective(r1: int, c1: int, r2: int, c2: int, n: int)
    requires
        n >= 2,
        0 <= r1 < c1 < n,
        0 <= r2 < c2 < n,
        encode_spec(r1, c1, n) == encode_spec(r2, c2, n),
    ensures
        r1 == r2 && c1 == c2,
{
    if r1 < r2 {
        lemma_cumul_step(r1, n);
        lemma_cumul_monotone(r1 + 1, r2, n);
        assert(encode_spec(r1, c1, n) < cumul_spec(r1 + 1, n));
        assert(cumul_spec(r1 + 1, n) <= cumul_spec(r2, n));
        assert(cumul_spec(r2, n) <= encode_spec(r2, c2, n));
    } else if r2 < r1 {
        lemma_cumul_step(r2, n);
        lemma_cumul_monotone(r2 + 1, r1, n);
        assert(encode_spec(r2, c2, n) < cumul_spec(r2 + 1, n));
        assert(cumul_spec(r2 + 1, n) <= cumul_spec(r1, n));
        assert(cumul_spec(r1, n) <= encode_spec(r1, c1, n));
    }
}

/// Encode `(row, col)` with `0 <= row < col < matrix_size` to its flat upper-triangle index.
pub fn encode_upper_tri(row: usize, col: usize, matrix_size: usize) -> (res: Option<u64>)
    ensures
        match res {
            Some(idx) => {
                matrix_size >= 2
                    && row < col
                    && col < matrix_size
                    && (idx as int) == encode_spec(row as int, col as int, matrix_size as int)
                    && (idx as int) < tri_pairs(matrix_size as int)
            }
            None => {
                matrix_size < 2
                    || row >= col
                    || col >= matrix_size
                    || encode_spec(row as int, col as int, matrix_size as int) > u64::MAX as int
            }
        },
{
    if matrix_size < 2 || row >= col || col >= matrix_size {
        return None;
    }
    let n = matrix_size as u128;
    let r = row as u128;
    let c = col as u128;
    proof {
        lemma_cumul_u128_no_overflow(r as int, n as int);
        lemma_cumul_step(r as int, n as int);
        lemma_cumul_monotone(r as int + 1, n as int - 1, n as int);
        lemma_cumul_at_end(n as int);
    }
    let base = (r * (2 * n - 1 - r)) / 2;
    let idx = base + (c - r - 1);
    if idx <= u64::MAX as u128 {
        Some(idx as u64)
    } else {
        None
    }
}

/// Map a flat upper-triangle index `flat_idx` to `(row, col)` with `0 <= row < col < matrix_size`.
pub fn decode_upper_tri(flat_idx: u64, matrix_size: usize) -> (res: Option<(usize, usize)>)
    ensures
        match res {
            Some(pair) => {
                matrix_size >= 2
                    && pair.0 < pair.1
                    && pair.1 < matrix_size
                    && encode_spec(pair.0 as int, pair.1 as int, matrix_size as int)
                        == (flat_idx as int)
            }
            None => {
                matrix_size < 2 || (flat_idx as int) >= tri_pairs(matrix_size as int)
            }
        },
{
    if matrix_size < 2 {
        return None;
    }
    let n = matrix_size as u128;
    proof {
        lemma_cumul_u128_no_overflow(n as int - 1, n as int);
        lemma_cumul_at_end(n as int);
        assert((n as int) * ((n as int) - 1) <= u128::MAX as int) by (nonlinear_arith)
            requires 2 <= n as int <= u64::MAX as int;
    }
    let total = (n * (n - 1)) / 2;
    let k = flat_idx as u128;
    if k >= total {
        return None;
    }

    let mut lo: u128 = 0;
    let mut hi: u128 = n - 2;
    while lo < hi
        invariant
            2 <= n <= usize::MAX as u128,
            lo <= hi <= n - 2,
            k < total,
            (total as int) == tri_pairs(n as int),
            cumul_spec(lo as int, n as int) <= k as int,
            (k as int) < cumul_spec(hi as int + 1, n as int),
        decreases hi - lo,
    {
        let mid = lo + (hi - lo + 1) / 2;
        proof {
            lemma_cumul_u128_no_overflow(mid as int, n as int);
        }
        let cm = (mid * (2 * n - 1 - mid)) / 2;
        if cm <= k {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }

    proof {
        lemma_cumul_u128_no_overflow(lo as int, n as int);
        lemma_cumul_step(lo as int, n as int);
    }
    let base = (lo * (2 * n - 1 - lo)) / 2;
    let col_offset = k - base;
    let col = lo + 1 + col_offset;
    Some((lo as usize, col as usize))
}

} // verus!
