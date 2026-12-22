// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified CSR offset prefix-sum builder.

use vstd::prelude::*;

verus! {

pub open spec fn seq_sum(s: Seq<usize>, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        seq_sum(s, n - 1) + (s[n - 1] as int)
    }
}

proof fn lemma_seq_sum_monotone(s: Seq<usize>, i: int, j: int)
    requires
        0 <= i <= j <= s.len(),
    ensures
        seq_sum(s, i) <= seq_sum(s, j),
    decreases j - i,
{
    if i < j {
        lemma_seq_sum_monotone(s, i, j - 1);
    }
}

proof fn lemma_seq_sum_nonneg(s: Seq<usize>, n: int)
    requires
        0 <= n <= s.len(),
    ensures
        seq_sum(s, n) >= 0,
    decreases n,
{
    if n > 0 {
        lemma_seq_sum_nonneg(s, n - 1);
    }
}

/// Build CSR `offsets` of length `counts.len() + 1` with `offsets[0] == 0`
/// and `offsets[i + 1] - offsets[i] == counts[i]`, returning `None` if and only
/// if the exact sum exceeds `usize::MAX`.
pub fn build_csr_offsets(counts: &[usize]) -> (res: Option<Vec<usize>>)
    ensures
        match res {
            Some(offsets) => {
                offsets@.len() == counts@.len() + 1
                    && offsets@[0] == 0
                    && seq_sum(counts@, counts@.len() as int) <= usize::MAX as int
                    && (forall|i: int| 0 <= i <= counts@.len()
                        ==> (offsets@[i] as int) == seq_sum(counts@, i))
                    && (forall|i: int| 0 <= i < counts@.len()
                        ==> (offsets@[i + 1] as int) - (offsets@[i] as int) == (counts@[i] as int))
                    && (forall|i: int, j: int| 0 <= i <= j <= counts@.len()
                        ==> offsets@[i] <= offsets@[j])
            }
            None => seq_sum(counts@, counts@.len() as int) > usize::MAX as int,
        },
{
    let n = counts.len();
    let mut offsets: Vec<usize> = Vec::new();
    offsets.push(0);
    let mut acc: usize = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            n == counts@.len(),
            offsets@.len() == i + 1,
            offsets@[0] == 0,
            (acc as int) == seq_sum(counts@, i as int),
            forall|k: int| 0 <= k <= i as int ==> (offsets@[k] as int) == seq_sum(counts@, k),
        decreases n - i,
    {
        if let Some(next) = acc.checked_add(counts[i]) {
            acc = next;
            offsets.push(acc);
            i = i + 1;
        } else {
            proof {
                assert(seq_sum(counts@, i as int + 1) == (acc as int) + (counts@[i as int] as int));
                assert(seq_sum(counts@, i as int + 1) > usize::MAX as int);
                lemma_seq_sum_monotone(counts@, i as int + 1, n as int);
            }
            return None;
        }
    }
    proof {
        assert forall|a: int, b: int| 0 <= a <= b <= counts@.len()
            implies offsets@[a] <= offsets@[b] by {
            lemma_seq_sum_monotone(counts@, a, b);
        };
    }
    Some(offsets)
}

} // verus!
