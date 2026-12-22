// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified `O(N)` Erdős–Gallai graphicability test on a descending degree sequence.
//!
//! Proves that the suffix-sum + monotone-pointer algorithm returns `true` if and only if
//! the textbook Erdős–Gallai theorem holds for all `k in 1..=N`, with parity and degree bounds.

use vstd::prelude::*;

verus! {

pub open spec fn is_sorted_desc(d: Seq<usize>) -> bool {
    forall|i: int, j: int| 0 <= i <= j < d.len() ==> d[i] >= d[j]
}

pub open spec fn sum_range(d: Seq<usize>, lo: int, hi: int) -> int
    decreases hi - lo,
{
    if hi <= lo {
        0
    } else {
        sum_range(d, lo, hi - 1) + (d[hi - 1] as int)
    }
}

pub open spec fn min_int(a: int, b: int) -> int {
    if a <= b { a } else { b }
}

pub open spec fn min_deg_sum(d: Seq<usize>, lo: int, hi: int, k: int) -> int
    decreases hi - lo,
{
    if hi <= lo {
        0
    } else {
        min_deg_sum(d, lo, hi - 1, k) + min_int(d[hi - 1] as int, k)
    }
}

pub open spec fn erdos_gallai_holds(d: Seq<usize>) -> bool {
    (forall|i: int| 0 <= i < d.len() ==> (d[i] as int) < d.len())
        && (sum_range(d, 0, d.len() as int) % 2 == 0)
        && (forall|k: int| 1 <= k <= d.len()
            ==> sum_range(d, 0, k) <= k * (k - 1) + min_deg_sum(d, k, d.len() as int, k))
}

proof fn lemma_sum_range_split(d: Seq<usize>, a: int, b: int, c: int)
    requires
        0 <= a <= b <= c <= d.len(),
    ensures
        sum_range(d, a, c) == sum_range(d, a, b) + sum_range(d, b, c),
    decreases c - b,
{
    if b < c {
        lemma_sum_range_split(d, a, b, c - 1);
    }
}

proof fn lemma_sum_range_step_left(d: Seq<usize>, a: int, b: int)
    requires
        0 <= a < b <= d.len(),
    ensures
        sum_range(d, a, b) == (d[a] as int) + sum_range(d, a + 1, b),
    decreases b - a,
{
    if a + 1 < b {
        lemma_sum_range_step_left(d, a, b - 1);
    } else {
        assert(sum_range(d, a, a) == 0);
        assert(sum_range(d, a + 1, a + 1) == 0);
    }
}

proof fn lemma_sum_range_bound(d: Seq<usize>, a: int, b: int)
    requires
        0 <= a <= b <= d.len(),
        forall|i: int| 0 <= i < d.len() ==> (d[i] as int) < d.len(),
    ensures
        0 <= sum_range(d, a, b) <= (b - a) * d.len(),
    decreases b - a,
{
    if a < b {
        lemma_sum_range_bound(d, a, b - 1);
        assert((b - 1 - a) * d.len() + d.len() == (b - a) * d.len()) by (nonlinear_arith);
    }
}

proof fn lemma_min_deg_sum_split(d: Seq<usize>, a: int, b: int, c: int, k: int)
    requires
        0 <= a <= b <= c <= d.len(),
    ensures
        min_deg_sum(d, a, c, k) == min_deg_sum(d, a, b, k) + min_deg_sum(d, b, c, k),
    decreases c - b,
{
    if b < c {
        lemma_min_deg_sum_split(d, a, b, c - 1, k);
    }
}

proof fn lemma_min_deg_sum_all_ge(d: Seq<usize>, a: int, b: int, k: int)
    requires
        0 <= a <= b <= d.len(),
        forall|i: int| a <= i < b ==> (d[i] as int) >= k,
    ensures
        min_deg_sum(d, a, b, k) == (b - a) * k,
    decreases b - a,
{
    if a < b {
        lemma_min_deg_sum_all_ge(d, a, b - 1, k);
        assert(min_int(d[b - 1] as int, k) == k);
        assert((b - 1 - a) * k + k == (b - a) * k) by (nonlinear_arith);
    } else {
        assert((b - a) * k == 0) by (nonlinear_arith)
            requires a == b;
    }
}

proof fn lemma_min_deg_sum_all_lt(d: Seq<usize>, a: int, b: int, k: int)
    requires
        0 <= a <= b <= d.len(),
        k >= 0,
        forall|i: int| a <= i < b ==> (d[i] as int) <= k,
    ensures
        min_deg_sum(d, a, b, k) == sum_range(d, a, b),
        0 <= min_deg_sum(d, a, b, k) <= (b - a) * k,
    decreases b - a,
{
    if a < b {
        lemma_min_deg_sum_all_lt(d, a, b - 1, k);
        assert(min_int(d[b - 1] as int, k) == (d[b - 1] as int));
        assert((b - 1 - a) * k + k == (b - a) * k) by (nonlinear_arith);
    } else {
        assert((b - a) * k == 0) by (nonlinear_arith)
            requires a == b;
    }
}

proof fn lemma_u128_fits_n_sq(n: int)
    requires
        0 <= n <= usize::MAX as int,
    ensures
        n * n <= u128::MAX as int,
{
    assert(n <= u64::MAX as int);
    assert(n * n <= (u64::MAX as int) * (u64::MAX as int)) by (nonlinear_arith)
        requires 0 <= n <= u64::MAX as int;
}

/// Exact `O(N)` Erdős–Gallai test on a non-increasing degree sequence `sorted`.
pub fn is_graphical_sorted_desc(sorted: &[usize]) -> (res: bool)
    requires
        is_sorted_desc(sorted@),
    ensures
        res == erdos_gallai_holds(sorted@),
{
    let n = sorted.len();
    if n == 0 {
        return true;
    }

    let mut sum: u128 = 0;
    let mut idx: usize = 0;
    while idx < n
        invariant
            idx <= n,
            n == sorted@.len(),
            forall|i: int| 0 <= i < idx as int ==> (sorted@[i] as int) < n,
            (sum as int) == sum_range(sorted@, 0, idx as int),
            (sum as int) <= (idx as int) * (n as int),
        decreases n - idx,
    {
        let d = sorted[idx];
        if d >= n {
            return false;
        }
        proof {
            lemma_u128_fits_n_sq(n as int);
            assert((idx as int) * (n as int) + (n as int) == ((idx as int) + 1) * (n as int)) by (nonlinear_arith);
            assert(((idx as int) + 1) * (n as int) <= (n as int) * (n as int)) by (nonlinear_arith)
                requires idx < n;
        }
        sum = sum + (d as u128);
        idx = idx + 1;
    }

    if sum % 2 != 0 {
        return false;
    }

    let mut suffix: Vec<u128> = Vec::new();
    suffix.push(0u128);
    let mut z: usize = 0;
    while z < n
        invariant
            z <= n,
            suffix@.len() == z + 1,
            forall|i: int| 0 <= i <= z as int ==> suffix@[i] == 0u128,
        decreases n - z,
    {
        suffix.push(0u128);
        z = z + 1;
    }

    let mut rev: usize = n;
    while rev > 0
        invariant
            0 <= rev <= n,
            n == sorted@.len(),
            suffix@.len() == n + 1,
            forall|i: int| 0 <= i < n ==> (sorted@[i] as int) < n,
            forall|i: int| rev as int <= i <= n as int
                ==> (suffix@[i] as int) == sum_range(sorted@, i, n as int),
        decreases rev,
    {
        let pos = rev - 1;
        proof {
            lemma_sum_range_step_left(sorted@, pos as int, n as int);
            lemma_sum_range_bound(sorted@, pos as int, n as int);
            lemma_u128_fits_n_sq(n as int);
            assert((n as int - pos as int) * (n as int) <= (n as int) * (n as int)) by (nonlinear_arith)
                requires 0 <= pos < n;
        }
        let val = suffix[rev] + (sorted[pos] as u128);
        suffix.set(pos, val);
        rev = pos;
    }

    let mut prefix: u128 = 0;
    let mut split: usize = n;
    let mut k_idx: usize = 0;
    while k_idx < n
        invariant
            k_idx <= n,
            n == sorted@.len(),
            is_sorted_desc(sorted@),
            suffix@.len() == n + 1,
            forall|i: int| 0 <= i < n ==> (sorted@[i] as int) < n,
            sum_range(sorted@, 0, n as int) % 2 == 0,
            forall|i: int| 0 <= i <= n as int
                ==> (suffix@[i] as int) == sum_range(sorted@, i, n as int),
            (prefix as int) == sum_range(sorted@, 0, k_idx as int),
            0 <= split <= n,
            forall|j: int| split as int <= j < n as int ==> (sorted@[j] as int) < (k_idx as int),
            forall|j: int| 0 <= j < split as int ==> (sorted@[j] as int) >= (k_idx as int),
            forall|m: int| 1 <= m <= k_idx as int
                ==> sum_range(sorted@, 0, m) <= m * (m - 1) + min_deg_sum(sorted@, m, n as int, m),
        decreases n - k_idx,
    {
        let k = k_idx + 1;
        proof {
            lemma_sum_range_bound(sorted@, 0, k as int);
            lemma_u128_fits_n_sq(n as int);
            assert((k as int) * (n as int) <= (n as int) * (n as int)) by (nonlinear_arith)
                requires 1 <= k <= n;
        }
        prefix = prefix + (sorted[k_idx] as u128);

        while split > 0 && sorted[split - 1] < k
            invariant
                0 <= split <= n,
                1 <= k <= n,
                n == sorted@.len(),
                is_sorted_desc(sorted@),
                forall|j: int| split as int <= j < n as int ==> (sorted@[j] as int) < (k as int),
            decreases split,
        {
            split = split - 1;
        }

        let ge_count: u128 = if split > k { (split - k) as u128 } else { 0u128 };
        let tail_start: usize = if split > k { split } else { k };
        let k_u128 = k as u128;

        proof {
            assert(forall|j: int| 0 <= j < split as int ==> (sorted@[j] as int) >= (k as int)) by {
                if split > 0 {
                    assert(sorted@[split as int - 1] >= k);
                }
            };
            if split > k {
                lemma_min_deg_sum_split(sorted@, k as int, split as int, n as int, k as int);
                lemma_min_deg_sum_all_ge(sorted@, k as int, split as int, k as int);
                lemma_min_deg_sum_all_lt(sorted@, split as int, n as int, k as int);
                assert((ge_count as int) * (k as int) + (suffix@[tail_start as int] as int)
                    <= (n as int - k as int) * (k as int)) by (nonlinear_arith)
                    requires
                        (ge_count as int) == (split as int) - (k as int),
                        tail_start == split,
                        0 <= (suffix@[tail_start as int] as int) <= (n as int - split as int) * (k as int);
            } else {
                lemma_min_deg_sum_all_lt(sorted@, k as int, n as int, k as int);
                assert((ge_count as int) * (k as int) + (suffix@[tail_start as int] as int)
                    <= (n as int - k as int) * (k as int)) by (nonlinear_arith)
                    requires
                        ge_count == 0,
                        tail_start == k,
                        0 <= (suffix@[tail_start as int] as int) <= (n as int - k as int) * (k as int);
            }
            lemma_u128_fits_n_sq(n as int);
            assert((k as int) * (k as int - 1) + (n as int - k as int) * (k as int)
                <= (n as int) * (n as int)) by (nonlinear_arith)
                requires 1 <= k <= n;
            assert((k as int) * (k as int - 1) + (ge_count as int) * (k as int)
                <= (n as int) * (n as int)) by (nonlinear_arith)
                requires
                    1 <= k <= n,
                    0 <= (suffix@[tail_start as int] as int),
                    (ge_count as int) * (k as int) + (suffix@[tail_start as int] as int)
                        <= (n as int - k as int) * (k as int),
                    (k as int) * (k as int - 1) + (n as int - k as int) * (k as int)
                        <= (n as int) * (n as int);
        }

        let rhs = k_u128 * (k_u128 - 1) + ge_count * k_u128 + suffix[tail_start];
        if prefix > rhs {
            return false;
        }
        k_idx = k;
    }

    true
}

} // verus!
