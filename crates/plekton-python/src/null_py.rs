// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! `plekton.null` bindings — degree-preserving null models & Rayon Monte Carlo tests.

#![allow(
    clippy::needless_pass_by_value,
    reason = "PyO3 hands #[pyfunction] owned PyReadonly array guards by value"
)]

use ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use plekton::{
    configuration_model_simple as cm_simple, is_graphical as is_graphical_core,
    null_distribution as null_dist_core, rewire_degree_preserving as rewire_core,
    rewire_degree_preserving_batch as rewire_batch_core, summarise_null_samples,
    NullDistributionResult, NullMetric, SynthGraphError,
};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyList, PyModule},
    Bound,
};

use crate::edges_py::{pairs_to_array2, read_edges, read_labels, try_to_i64};

fn map_err(e: SynthGraphError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn read_degrees(degrees: &PyReadonlyArray1<'_, i64>) -> PyResult<Vec<usize>> {
    let slice = degrees
        .as_slice()
        .map_err(|_| PyValueError::new_err("degrees must be C-contiguous"))?;
    let mut out = Vec::with_capacity(slice.len());
    for (idx, &d) in slice.iter().enumerate() {
        let deg = usize::try_from(d).map_err(|_| {
            PyValueError::new_err(format!("degrees[{idx}] must be non-negative, got {d}"))
        })?;
        out.push(deg);
    }
    Ok(out)
}

fn edges_to_array2(edges: Vec<(usize, usize)>) -> Result<Array2<i64>, String> {
    let pairs = edges
        .into_iter()
        .map(|(u, v)| Ok([try_to_i64(u, "edge source")?, try_to_i64(v, "edge target")?]))
        .collect::<Result<Vec<[i64; 2]>, String>>()?;
    pairs_to_array2(pairs)
}

fn null_result_to_dict(
    py: Python<'_>,
    res: NullDistributionResult,
    seed: u64,
) -> PyResult<Bound<'_, PyDict>> {
    let sample_arr = Array1::from(
        res.samples
            .into_iter()
            .map(|v| v.unwrap_or(f64::NAN))
            .collect::<Vec<f64>>(),
    )
    .into_pyarray(py);
    let out = PyDict::new(py);
    out.set_item("observed", res.observed)?;
    out.set_item("samples", sample_arr)?;
    out.set_item("n_valid", res.n_valid)?;
    out.set_item("mean", res.mean)?;
    out.set_item("std", res.std)?;
    out.set_item("z_score", res.z_score)?;
    out.set_item("p_two_sided", res.p_two_sided)?;
    out.set_item("p_greater", res.p_greater)?;
    out.set_item("p_less", res.p_less)?;
    out.set_item("seed", seed)?;
    Ok(out)
}

#[pyfunction]
fn is_graphical<'py>(py: Python<'py>, degrees: PyReadonlyArray1<'py, i64>) -> PyResult<bool> {
    let degs = read_degrees(&degrees)?;
    Ok(py.allow_threads(|| is_graphical_core(&degs)))
}

#[pyfunction]
#[pyo3(signature = (degrees, n_swaps, seed))]
fn configuration_model_simple<'py>(
    py: Python<'py>,
    degrees: PyReadonlyArray1<'py, i64>,
    n_swaps: Option<usize>,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let degs = read_degrees(&degrees)?;
    let arr = py
        .allow_threads(|| {
            let edges = cm_simple(&degs, n_swaps, Some(seed))?;
            edges_to_array2(edges).map_err(SynthGraphError::GenerationFailed)
        })
        .map_err(map_err)?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (n_nodes, edges, n_swaps, seed))]
fn rewire_degree_preserving<'py>(
    py: Python<'py>,
    n_nodes: usize,
    edges: PyReadonlyArray2<'py, i64>,
    n_swaps: Option<usize>,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let edge_pairs = read_edges(&edges, n_nodes)?;
    let arr = py
        .allow_threads(|| {
            let rewired = rewire_core(n_nodes, &edge_pairs, n_swaps, Some(seed))?;
            edges_to_array2(rewired).map_err(SynthGraphError::GenerationFailed)
        })
        .map_err(map_err)?;
    Ok(arr.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (n_nodes, edges, n_samples, n_swaps, seed))]
fn rewire_degree_preserving_batch<'py>(
    py: Python<'py>,
    n_nodes: usize,
    edges: PyReadonlyArray2<'py, i64>,
    n_samples: usize,
    n_swaps: Option<usize>,
    seed: u64,
) -> PyResult<Bound<'py, PyList>> {
    let edge_pairs = read_edges(&edges, n_nodes)?;
    let arrays = py
        .allow_threads(|| {
            let batch = rewire_batch_core(n_nodes, &edge_pairs, n_samples, n_swaps, seed)?;
            batch
                .into_iter()
                .map(|e| edges_to_array2(e).map_err(SynthGraphError::GenerationFailed))
                .collect::<Result<Vec<Array2<i64>>, SynthGraphError>>()
        })
        .map_err(map_err)?;
    let list = PyList::empty(py);
    for arr in arrays {
        list.append(arr.into_pyarray(py))?;
    }
    Ok(list)
}

#[pyfunction]
#[pyo3(signature = (n_nodes, edges, labels, metric, n_samples, n_swaps, seed))]
#[allow(
    clippy::too_many_arguments,
    reason = "flat PyO3 binding for Rayon Monte Carlo null distribution"
)]
fn null_distribution<'py>(
    py: Python<'py>,
    n_nodes: usize,
    edges: PyReadonlyArray2<'py, i64>,
    labels: Option<PyReadonlyArray1<'py, i64>>,
    metric: &str,
    n_samples: usize,
    n_swaps: Option<usize>,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let parsed_metric = match metric {
        "clustering" => NullMetric::Clustering,
        "transitivity" => NullMetric::Transitivity,
        "assortativity" => NullMetric::Assortativity,
        "homophily" => NullMetric::Homophily,
        "node_homophily" => NullMetric::NodeHomophily,
        "adjusted_homophily" => NullMetric::AdjustedHomophily,
        "label_informativeness" => NullMetric::LabelInformativeness,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown metric '{other}' (expected clustering, transitivity, assortativity, \
                 homophily, node_homophily, adjusted_homophily, label_informativeness)"
            )));
        }
    };
    let edge_pairs = read_edges(&edges, n_nodes)?;
    let lbls = labels.as_ref().map(read_labels).transpose()?;
    let res = py
        .allow_threads(|| {
            null_dist_core(
                n_nodes,
                &edge_pairs,
                lbls.as_deref(),
                parsed_metric,
                n_samples,
                n_swaps,
                seed,
            )
        })
        .map_err(map_err)?;
    null_result_to_dict(py, res, seed)
}

#[pyfunction]
#[pyo3(signature = (observed, samples, seed))]
fn summarise_samples(
    py: Python<'_>,
    observed: Option<f64>,
    samples: Vec<Option<f64>>,
    seed: u64,
) -> PyResult<Bound<'_, PyDict>> {
    let res = summarise_null_samples(observed, samples);
    null_result_to_dict(py, res, seed)
}

pub fn register<'py>(
    py: Python<'py>,
    parent: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyModule>> {
    let m = PyModule::new(py, "null")?;
    m.add_function(wrap_pyfunction!(is_graphical, &m)?)?;
    m.add_function(wrap_pyfunction!(configuration_model_simple, &m)?)?;
    m.add_function(wrap_pyfunction!(rewire_degree_preserving, &m)?)?;
    m.add_function(wrap_pyfunction!(rewire_degree_preserving_batch, &m)?)?;
    m.add_function(wrap_pyfunction!(null_distribution, &m)?)?;
    m.add_function(wrap_pyfunction!(summarise_samples, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(m)
}
