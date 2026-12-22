// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Formally verified (Verus / Z3, ∀ N) discrete kernels for `plekton`.
//!
//! Verified with zero `assume`, zero `admit`, zero `external_body`, zero `unsafe`.
//! Executable bodies are kept strictly identical to `crates/plekton-kernels`
//! and checked automatically by `scripts/verify_verus_sync.py`.

pub mod budget;
pub mod canonical;
pub mod components;
pub mod csr;
pub mod graphical;
pub mod havel_hakimi;
pub mod isolates;
pub mod swap;
pub mod union_find;
pub mod upper_tri;
