// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified (Verus / Z3, `∀ N`) zero-dependency discrete graph kernels.
//!
//! Each module in this crate corresponds token-for-token (checked in CI by
//! `scripts/verify_verus_sync.py`) to its formally verified counterpart in
//! `crates/plekton-verus`, proven with zero `assume`, zero `admit`, zero
//! `external_body`, and zero `unsafe`.
//!
//! # Verified Modules
//!
//! | Module | Core theorem proven `∀ N` |
//! |---|---|
//! | [`upper_tri`] | Exact bijection between `0..N(N-1)/2` and `{(r, c) \| 0 <= r < c < N}` |
//! | [`graphical`] | Exact equivalence of `O(N)` suffix/pointer pass to Erdős–Gallai |
//! | [`union_find`] | Acyclicity, termination, and exact component accounting for `Guard::Forest` |
//! | [`budget`] | Exact unbounded-integer `a * b <= max_total` capacity guard |
//! | [`canonical`] | Symmetry, ordering, idempotence, and simple-edge validity |
//! | [`csr`] | Overflow-free monotone CSR prefix sums with exact slice lengths |

#![warn(missing_docs)]

pub mod budget;
pub mod canonical;
pub mod csr;
pub mod graphical;
pub mod union_find;
pub mod upper_tri;
