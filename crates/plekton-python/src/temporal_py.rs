// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! `plekton.temporal` bindings — deterministic temporal graph generators.

#![allow(
    clippy::needless_pass_by_value,
    reason = "PyO3 hands #[pyfunction] owned PyReadonly array guards by value"
)]

use ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2};
use plekton::{
    fit_hawkes_params_core, fit_hawkes_params_undirected_core, generate_coupled_signals_core,
    generate_temporal_events_core, generate_temporal_events_with_sizes,
    generate_temporal_snapshots_core, generate_temporal_snapshots_with_sizes, SynthGraphError,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyModule, Bound};

use crate::{
    edges_py::{read_edges, try_to_i64, usize_edges_to_array2_synth as edges_to_array2},
    err as map_err,
    interrupt::interruptible,
};

type SignalsPyOut<'py> = (Bound<'py, PyArray3<f64>>, Bound<'py, PyArray1<f64>>);

#[pyfunction]
#[pyo3(signature = (
    n_nodes, edges, weights, directed, n_steps, n_dims,
    coupling, persistence, noise_std, seed
))]
#[allow(
    clippy::too_many_arguments,
    reason = "flat PyO3 binding for coupled signal generation"
)]
fn generate_coupled_signals<'py>(
    py: Python<'py>,
    n_nodes: usize,
    edges: PyReadonlyArray2<'py, i64>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    directed: bool,
    n_steps: usize,
    n_dims: usize,
    coupling: f64,
    persistence: f64,
    noise_std: f64,
    seed: u64,
) -> PyResult<SignalsPyOut<'py>> {
    let edge_pairs = read_edges(&edges, n_nodes)?;
    let weight_vec = match weights {
        Some(ref w) => Some(
            w.as_slice()
                .map_err(|_| PyValueError::new_err("weights must be C-contiguous"))?
                .to_vec(),
        ),
        None => None,
    };
    let (signals, times) = py
        .allow_threads(|| {
            let res = generate_coupled_signals_core(
                n_nodes,
                &edge_pairs,
                weight_vec.as_deref(),
                directed,
                n_steps,
                n_dims,
                coupling,
                persistence,
                noise_std,
                Some(seed),
            )?;
            let sig =
                Array3::from_shape_vec((res.n_nodes, res.n_steps, res.n_dims), res.signals_flat)
                    .map_err(|e| {
                        SynthGraphError::GenerationFailed(format!("signals shape: {e}"))
                    })?;
            Ok::<_, SynthGraphError>((sig, Array1::from(res.times)))
        })
        .map_err(map_err)?;
    Ok((signals.into_pyarray(py), times.into_pyarray(py)))
}

type EventsPyOut<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
);

#[pyfunction]
#[pyo3(signature = (
    n_nodes, n_communities, duration, rate, homophily, burstiness,
    activity_exponent, hawkes_decay, directed, seed, block_sizes=None
))]
#[allow(
    clippy::too_many_arguments,
    reason = "flat PyO3 binding for ADN + Hawkes temporal event stream generation"
)]
fn generate_temporal_events(
    py: Python<'_>,
    n_nodes: usize,
    n_communities: usize,
    duration: f64,
    rate: f64,
    homophily: f64,
    burstiness: f64,
    activity_exponent: Option<f64>,
    hawkes_decay: Option<f64>,
    directed: bool,
    seed: u64,
    block_sizes: Option<Vec<usize>>,
) -> PyResult<EventsPyOut<'_>> {
    let (eids, edges, timestamps, labels) = py
        .allow_threads(|| {
            let res = block_sizes.map_or_else(
                || {
                    generate_temporal_events_core(
                        n_nodes,
                        n_communities,
                        duration,
                        rate,
                        homophily,
                        burstiness,
                        activity_exponent,
                        hawkes_decay,
                        directed,
                        Some(seed),
                    )
                },
                |sizes| {
                    generate_temporal_events_with_sizes(
                        &sizes,
                        duration,
                        rate,
                        homophily,
                        burstiness,
                        activity_exponent,
                        hawkes_decay,
                        directed,
                        Some(seed),
                    )
                },
            )?;
            let edge_arr = edges_to_array2(res.edges)?;
            let lbl_vec = res
                .node_labels
                .into_iter()
                .map(|c| try_to_i64(c, "node label"))
                .collect::<Result<Vec<i64>, String>>()
                .map_err(SynthGraphError::GenerationFailed)?;
            Ok::<_, SynthGraphError>((
                Array1::from(res.event_ids),
                edge_arr,
                Array1::from(res.timestamps),
                Array1::from(lbl_vec),
            ))
        })
        .map_err(map_err)?;
    Ok((
        eids.into_pyarray(py),
        edges.into_pyarray(py),
        timestamps.into_pyarray(py),
        labels.into_pyarray(py),
    ))
}

type SnapshotsPyOut<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<i64>>,
);

#[pyfunction]
#[pyo3(signature = (
    n_nodes, n_communities, n_steps, p_in, p_out, p_stay, label_switch_prob, seed, block_sizes=None
))]
#[allow(
    clippy::too_many_arguments,
    reason = "flat PyO3 binding for dynamic SBM snapshot generation"
)]
fn generate_temporal_snapshots(
    py: Python<'_>,
    n_nodes: usize,
    n_communities: usize,
    n_steps: usize,
    p_in: f64,
    p_out: f64,
    p_stay: f64,
    label_switch_prob: f64,
    seed: u64,
    block_sizes: Option<Vec<usize>>,
) -> PyResult<SnapshotsPyOut<'_>> {
    let (times, edges, offsets, labels) = py
        .allow_threads(|| {
            let res = block_sizes.map_or_else(
                || {
                    generate_temporal_snapshots_core(
                        n_nodes,
                        n_communities,
                        n_steps,
                        p_in,
                        p_out,
                        p_stay,
                        label_switch_prob,
                        Some(seed),
                    )
                },
                |sizes| {
                    generate_temporal_snapshots_with_sizes(
                        &sizes,
                        n_steps,
                        p_in,
                        p_out,
                        p_stay,
                        label_switch_prob,
                        Some(seed),
                    )
                },
            )?;
            let edge_arr = edges_to_array2(res.edges)?;
            let off_vec = res
                .offsets
                .into_iter()
                .map(|o| try_to_i64(o, "snapshot offset"))
                .collect::<Result<Vec<i64>, String>>()
                .map_err(SynthGraphError::GenerationFailed)?;
            let lbl_vec = res
                .labels_per_step
                .into_iter()
                .map(|c| try_to_i64(c, "node label"))
                .collect::<Result<Vec<i64>, String>>()
                .map_err(SynthGraphError::GenerationFailed)?;
            let lbl_arr = Array2::from_shape_vec((n_steps, res.n_nodes), lbl_vec)
                .map_err(|e| SynthGraphError::GenerationFailed(format!("labels shape: {e}")))?;
            Ok::<_, SynthGraphError>((
                Array1::from(res.times),
                edge_arr,
                Array1::from(off_vec),
                lbl_arr,
            ))
        })
        .map_err(map_err)?;
    Ok((
        times.into_pyarray(py),
        edges.into_pyarray(py),
        offsets.into_pyarray(py),
        labels.into_pyarray(py),
    ))
}

#[pyfunction]
#[pyo3(signature = (n_nodes, sources, timestamps, duration))]
fn fit_hawkes_params(
    py: Python<'_>,
    n_nodes: usize,
    sources: PyReadonlyArray1<'_, i64>,
    timestamps: PyReadonlyArray1<'_, f64>,
    duration: f64,
) -> PyResult<(f64, Option<f64>)> {
    let src_view = sources.as_array();
    let mut src_usize = Vec::with_capacity(src_view.len());
    for &s in src_view {
        let u = usize::try_from(s)
            .map_err(|_| PyValueError::new_err(format!("negative source node id {s}")))?;
        src_usize.push(u);
    }
    let ts_vec: Vec<f64> = timestamps.as_array().iter().copied().collect();
    interruptible(py, || {
        fit_hawkes_params_core(n_nodes, &src_usize, &ts_vec, duration)
    })?
    .map_err(map_err)
}

#[pyfunction]
#[pyo3(signature = (n_nodes, sources, targets, timestamps, duration))]
fn fit_hawkes_params_undirected(
    py: Python<'_>,
    n_nodes: usize,
    sources: PyReadonlyArray1<'_, i64>,
    targets: PyReadonlyArray1<'_, i64>,
    timestamps: PyReadonlyArray1<'_, f64>,
    duration: f64,
) -> PyResult<(f64, Option<f64>)> {
    let ends = |array: &PyReadonlyArray1<'_, i64>| -> PyResult<Vec<usize>> {
        array
            .as_array()
            .iter()
            .map(|&id| {
                usize::try_from(id)
                    .map_err(|_| PyValueError::new_err(format!("negative node id {id}")))
            })
            .collect()
    };
    let src_vec = ends(&sources)?;
    let dst_vec = ends(&targets)?;
    if src_vec.len() != dst_vec.len() {
        return Err(PyValueError::new_err(format!(
            "sources length ({}) does not match targets length ({})",
            src_vec.len(),
            dst_vec.len()
        )));
    }
    let edges: Vec<(usize, usize)> = src_vec.into_iter().zip(dst_vec).collect();
    let ts_vec: Vec<f64> = timestamps.as_array().iter().copied().collect();
    interruptible(py, || {
        fit_hawkes_params_undirected_core(n_nodes, &edges, &ts_vec, duration)
    })?
    .map_err(map_err)
}

pub fn register<'py>(
    py: Python<'py>,
    parent: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyModule>> {
    let m = PyModule::new(py, "temporal")?;
    m.add_function(wrap_pyfunction!(generate_coupled_signals, &m)?)?;
    m.add_function(wrap_pyfunction!(generate_temporal_events, &m)?)?;
    m.add_function(wrap_pyfunction!(generate_temporal_snapshots, &m)?)?;
    m.add_function(wrap_pyfunction!(fit_hawkes_params, &m)?)?;
    m.add_function(wrap_pyfunction!(fit_hawkes_params_undirected, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(m)
}
