// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Shared line-streaming for newline-delimited record adapters (such as JSONL).
//!
//! Counting, limit enforcement, and the UTF-8 check live here once so every
//! line-oriented adapter applies identical record semantics.

use std::io::{BufRead, Read as _};

use crate::model::{AdapterError, Extraction, Limits};

/// Upper bound on a single line read from a line-oriented adapter (16 MiB).
/// Prevents an input lacking newlines from forcing an unbounded allocation.
pub const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;

/// Upper bound on cumulative input bytes read in one adapter pass (256 MiB).
/// Prevents many multi-megabyte lines from exhausting RAM before `build_bounded`.
/// This bound is fixed: split a larger input.
pub const MAX_INPUT_BYTES: usize = 256 * 1024 * 1024;

/// Feed each non-empty line to `map`, counting records and stopping at the limit.
///
/// A single invalid byte sequence in the middle of a large log should cost that one record,
/// not the whole run. So a line that is not valid UTF-8 is skipped and counted as
/// `invalid_utf8`. It is never repaired: with the bad bytes replaced, two different ids could
/// become one.
///
/// # Errors
/// [`AdapterError::TooLarge`] once `limits.max_records` lines have been read.
pub fn for_each_line<F>(
    input: &mut dyn BufRead,
    limits: Limits,
    mut map: F,
) -> Result<Extraction, AdapterError>
where
    F: FnMut(&str, &mut Extraction),
{
    let mut out = Extraction::default();
    let mut seen = 0usize;
    let mut raw_lines = 0usize;
    let mut total_bytes = 0usize;
    let mut first_line = true;
    let mut raw: Vec<u8> = Vec::new();
    // Cap total raw lines (including blank ones) so an infinite stream of empty lines cannot spin.
    let max_raw_lines = limits.max_records.saturating_mul(2).max(1_024);

    loop {
        raw.clear();
        // read_until rather than lines(): it never fails on invalid UTF-8, so the decision
        // about mangled bytes stays here instead of aborting the read. Bounded by MAX_LINE_BYTES
        // so a single-line file without '\n' cannot exhaust memory.
        let cap = (MAX_LINE_BYTES as u64).saturating_add(1);
        match (&mut *input).take(cap).read_until(b'\n', &mut raw) {
            Ok(0) => break,
            Ok(_) => {}
            Err(error) => {
                return Err(AdapterError::Unusable(format!(
                    "could not read input: {error}"
                )))
            }
        }
        if raw.len() > MAX_LINE_BYTES {
            return Err(AdapterError::TooLarge {
                seen: raw.len(),
                limit: MAX_LINE_BYTES,
                unit: "bytes in one line",
                knob: "MAX_LINE_BYTES",
            });
        }
        total_bytes = total_bytes.saturating_add(raw.len());
        if total_bytes > MAX_INPUT_BYTES {
            return Err(AdapterError::TooLarge {
                seen: total_bytes,
                limit: MAX_INPUT_BYTES,
                unit: "input bytes",
                knob: "MAX_INPUT_BYTES",
            });
        }
        raw_lines += 1;
        if raw_lines > max_raw_lines {
            return Err(AdapterError::TooLarge {
                seen: raw_lines,
                limit: max_raw_lines,
                unit: "raw lines",
                knob: "max_records",
            });
        }

        let bytes = if std::mem::take(&mut first_line) {
            raw.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&raw)
        } else {
            &raw
        };
        let line = std::str::from_utf8(bytes).map(str::trim);
        if line == Ok("") {
            continue;
        }

        seen += 1;
        if seen > limits.max_records {
            // Counted, not measured: the graph is discarded rather than reported on a
            // prefix. See `Limits` for why truncating would be worse than refusing.
            return Err(AdapterError::TooLarge {
                seen,
                limit: limits.max_records,
                unit: "records",
                knob: "max_records",
            });
        }

        match line {
            Ok(text) => map(text, &mut out),
            Err(_) => out.skip("invalid_utf8"),
        }
    }

    Ok(out)
}
