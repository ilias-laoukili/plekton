// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified CSR offset prefix-sum builder.

/// Build CSR `offsets` of length `counts.len() + 1` with `offsets[0] == 0`
/// and `offsets[i + 1] - offsets[i] == counts[i]`, returning `None` if and only
/// if the exact sum exceeds `usize::MAX`.
#[must_use]
#[allow(
    clippy::question_mark,
    reason = "matches Verus proof branch in crates/plekton-verus/src/csr.rs"
)]
pub fn build_csr_offsets(counts: &[usize]) -> Option<Vec<usize>> {
    let n = counts.len();
    let mut offsets: Vec<usize> = Vec::new();
    offsets.push(0);
    let mut acc: usize = 0;
    let mut i: usize = 0;
    while i < n {
        if let Some(next) = acc.checked_add(counts[i]) {
            acc = next;
            offsets.push(acc);
            i += 1;
        } else {
            return None;
        }
    }
    Some(offsets)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csr_offsets_basic_and_overflow() {
        assert_eq!(build_csr_offsets(&[]), Some(vec![0]));
        assert_eq!(build_csr_offsets(&[2, 0, 3]), Some(vec![0, 2, 2, 5]));
        assert_eq!(build_csr_offsets(&[usize::MAX, 1]), None);
    }
}
