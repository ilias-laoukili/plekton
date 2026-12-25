// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Shared `NumPy` edge-array and label-array readers for `PyO3` bindings.

use ndarray::Array2;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{
    exceptions::{PyIndexError, PyValueError},
    PyResult,
};

/// Saturating `usize -> i64` conversion for internal node indices bounded by RAM.
#[must_use]
pub fn to_i64(value: usize) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

/// Fallible `usize -> i64` conversion for untrusted external values (e.g. JSON ids).
pub fn try_to_i64(value: usize, what: &str) -> Result<i64, String> {
    i64::try_from(value).map_err(|_| format!("{what} ({value}) exceeds int64 max"))
}

/// Convert a `Vec<[i64; 2]>`-compatible edge list into an owned C-contiguous `(E, 2)` array.
pub fn pairs_to_array2(flat: Vec<[i64; 2]>) -> Result<Array2<i64>, String> {
    let n_edges = flat.len();
    let mut flat = flat.into_flattened();
    flat.shrink_to_fit();
    Array2::from_shape_vec((n_edges, 2), flat).map_err(|e| format!("edges shape error: {e}"))
}

/// Convert `Vec<(usize, usize)>` into an owned C-contiguous `(E, 2)` `i64` array,
/// reusing the underlying allocation in place whenever sizes match.
#[allow(
    clippy::cast_possible_wrap,
    reason = "every endpoint is checked against i64::MAX before the in-place cast"
)]
pub fn usize_edges_to_array2(edges: Vec<(usize, usize)>) -> Result<Array2<i64>, String> {
    let max_i64 = usize::try_from(i64::MAX).unwrap_or(usize::MAX);
    for &(u, v) in &edges {
        if u > max_i64 {
            return Err(format!("edge source ({u}) exceeds int64 max"));
        }
        if v > max_i64 {
            return Err(format!("edge target ({v}) exceeds int64 max"));
        }
    }
    let pairs: Vec<[i64; 2]> = edges
        .into_iter()
        .map(|(u, v)| [u as i64, v as i64])
        .collect();
    pairs_to_array2(pairs)
}

/// Convert `Vec<(usize, usize)>` into an owned `(E, 2)` array, mapping errors to
/// [`plekton::SynthGraphError::GenerationFailed`].
pub fn usize_edges_to_array2_synth(
    edges: Vec<(usize, usize)>,
) -> Result<Array2<i64>, plekton::SynthGraphError> {
    usize_edges_to_array2(edges).map_err(plekton::SynthGraphError::GenerationFailed)
}

/// Read an `[E, 2]` int64 edge array into `(usize, usize)` pairs, validating
/// that every endpoint lies in `[0, n_nodes)`.
///
/// Every binding that takes a graph comes through here, so a node count above
/// [`plekton::MAX_NODES`] is refused before anything is allocated per node.
#[allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    reason = "each index is bounds-checked as 0 <= idx < n_nodes before the cast"
)]
pub fn read_edges(
    edges: &PyReadonlyArray2<'_, i64>,
    n_nodes: usize,
) -> PyResult<Vec<(usize, usize)>> {
    if n_nodes > plekton::MAX_NODES {
        return Err(PyValueError::new_err(format!(
            "n_nodes ({n_nodes}) exceeds MAX_NODES ({})",
            plekton::MAX_NODES
        )));
    }
    let view = edges.as_array();
    if view.ncols() != 2 {
        return Err(PyValueError::new_err(format!(
            "edges must have shape [E, 2], got [_, {}]",
            view.ncols()
        )));
    }
    let bound = i64::try_from(n_nodes).unwrap_or(i64::MAX);
    let mut pairs = Vec::with_capacity(view.nrows());
    for row in view.rows() {
        let (u, v) = (row[0], row[1]);
        if u < 0 || v < 0 || u >= bound || v >= bound {
            return Err(PyIndexError::new_err(format!(
                "edge ({u}, {v}) out of bounds for n_nodes={n_nodes}"
            )));
        }
        pairs.push((u as usize, v as usize));
    }
    Ok(pairs)
}

/// Read a 1-D non-negative int64 label array into `Vec<usize>`.
pub fn read_labels(labels: &PyReadonlyArray1<'_, i64>) -> PyResult<Vec<usize>> {
    let view = labels.as_array();
    let mut out = Vec::with_capacity(view.len());
    for &lbl in view {
        let Ok(community) = usize::try_from(lbl) else {
            return Err(PyValueError::new_err(format!(
                "labels must be non-negative, got {lbl}"
            )));
        };
        out.push(community);
    }
    Ok(out)
}
