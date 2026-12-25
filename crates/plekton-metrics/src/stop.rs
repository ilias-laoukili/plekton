// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! The flag that plekton's Python bindings raise to end a long call on Ctrl+C.
//!
//! Not a public API. A long function reads [`flag`] once, on the thread that called it, then
//! looks at it in its loop. A thread that never called [`set`] gets a flag nobody raises. A
//! stopped function returns an error or a partial result, and the bindings discard both.

use std::{
    cell::RefCell,
    sync::{atomic::AtomicBool, Arc},
};

thread_local! {
    static FLAG: RefCell<Arc<AtomicBool>> = RefCell::default();
}

/// Sets the flag for the functions called from this thread.
pub fn set(flag: Arc<AtomicBool>) {
    FLAG.set(flag);
}

/// The flag of this thread.
#[must_use]
pub fn flag() -> Arc<AtomicBool> {
    FLAG.with_borrow(Arc::clone)
}
