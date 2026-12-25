// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Runs long native work so that Ctrl+C still ends it.

use std::{
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Condvar, Mutex, PoisonError,
    },
    thread,
    time::Duration,
};

use pyo3::{exceptions::PyImportError, prelude::*};

/// Longest time Ctrl+C goes unseen: too short to notice, and each look costs microseconds.
const POLL: Duration = Duration::from_millis(50);

/// `py.allow_threads(work)`, except that a signal handler that raises, as Ctrl+C does by
/// default, stops `work` and has its exception returned.
///
/// The loops in `work` must read the stop flag: `plekton_metrics::stop` or `plekton_fit::stop`.
pub fn interruptible<T: Send>(py: Python<'_>, work: impl FnOnce() -> T + Send) -> PyResult<T> {
    // Python runs signal handlers on its main thread only: elsewhere there is nothing to watch.
    // Nor is there while Python shuts down, when this import fails.
    let threading = match py.import("threading") {
        Ok(threading) => threading,
        Err(err) if err.is_instance_of::<PyImportError>(py) => return Ok(py.allow_threads(work)),
        Err(err) => return Err(err),
    };
    let main = threading.call_method0("main_thread")?.getattr("ident")?;
    if !main.eq(threading.call_method0("get_ident")?)? {
        return Ok(py.allow_threads(work));
    }
    py.allow_threads(|| {
        let stop = Arc::new(AtomicBool::new(false));
        // Not a channel: on macOS its timed wait kills a process made by `os.fork`.
        let (ended, wake) = (Mutex::new(false), Condvar::new());
        thread::scope(|scope| {
            let flag = Arc::clone(&stop);
            let worker = thread::Builder::new().spawn_scoped(scope, || {
                plekton_metrics::stop::set(Arc::clone(&flag));
                plekton_fit::stop::set(flag);
                let result = catch_unwind(AssertUnwindSafe(work));
                *ended.lock().unwrap_or_else(PoisonError::into_inner) = true;
                wake.notify_one();
                result
            })?;
            let still_working = || {
                let guard = ended.lock().unwrap_or_else(PoisonError::into_inner);
                wake.wait_timeout_while(guard, POLL, |ended| !*ended)
                    .unwrap_or_else(PoisonError::into_inner)
                    .1
                    .timed_out()
            };
            let mut signals: PyResult<()> = Ok(());
            while signals.is_ok() && still_working() {
                signals = Python::with_gil(|py| {
                    py.check_signals()
                        .inspect_err(|_| stop.store(true, Ordering::Relaxed))
                });
            }
            match worker.join().and_then(|result| result) {
                Ok(value) => signals.map(|()| value),
                Err(panic) => resume_unwind(panic),
            }
        })
    })
}
