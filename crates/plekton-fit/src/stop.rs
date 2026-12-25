// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! The flag that plekton's Python bindings raise to end a long call on Ctrl+C.
//!
//! Not a public API. A copy of `plekton_metrics::stop`, like `count_to_f64`: this crate depends
//! on `plekton-kernels` alone. A stopped detector returns a partial result, which the bindings
//! discard.

use std::{
    cell::RefCell,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

thread_local! {
    static FLAG: RefCell<Arc<AtomicBool>> = RefCell::default();
}

/// Sets the flag for the functions called from this thread.
pub fn set(flag: Arc<AtomicBool>) {
    FLAG.set(flag);
}

/// Whether the flag of this thread is raised: the detectors look before each round.
pub(crate) fn raised() -> bool {
    FLAG.with_borrow(|flag| flag.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{detect_label_propagation, detect_overlapping, Detection, Partition};

    #[test]
    fn a_raised_flag_ends_both_detectors() {
        let triangle = [(0, 1), (0, 2), (1, 2)];
        set(Arc::new(AtomicBool::new(true)));
        let overlapping = detect_overlapping(&triangle, 3, 1, 100, 0.1);
        let partition = detect_label_propagation(&triangle, 3, 1, 100);
        set(Arc::default());

        assert_eq!(overlapping.communities.len(), 0);
        assert_eq!(
            detect_overlapping(&triangle, 3, 1, 100, 0.1).communities,
            [[0, 1, 2]]
        );
        let Partition::Detected { detection, .. } = partition else {
            panic!("label propagation returns a detected partition");
        };
        assert_eq!(
            detection,
            Detection::LabelPropagation {
                seed: 1,
                rounds_used: 0,
                converged: false
            }
        );
    }
}
