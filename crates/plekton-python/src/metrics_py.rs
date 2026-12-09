// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! `plekton.metrics` bindings — structural graph metrics over edge lists.

#![allow(
    clippy::needless_pass_by_value,
    reason = "PyO3 hands #[pyfunction] owned PyReadonly array guards by value"
)]

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use plekton_metrics::{
    assortativity::degree_assortativity,
    clustering::compute_clustering_coefficient,
    components::count_components,
    degree_distribution::{degree_sequence, ks_distance, summarise},
    density::density as graph_density,
    dirichlet::dirichlet_energy as compute_dirichlet_energy,
    homophily::{
        adjusted_homophily as compute_adjusted_homophily, compute_homophily,
        label_informativeness as compute_label_informativeness,
        node_homophily as compute_node_homophily,
    },
    mixing::attribute_mixing as compute_attribute_mixing,
    transitivity::transitivity as compute_transitivity,
};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyModule},
    Bound,
};

use crate::edges_py::{read_edges, read_labels};

#[pyfunction]
fn homophily<'py>(
    py: Python<'py>,
    edges: PyReadonlyArray2<'py, i64>,
    labels: PyReadonlyArray1<'py, i64>,
) -> PyResult<Option<f64>> {
    let lbls = read_labels(&labels)?;
    let edge_pairs = read_edges(&edges, lbls.len())?;
    py.allow_threads(|| compute_homophily(&edge_pairs, &lbls))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn node_homophily<'py>(
    py: Python<'py>,
    n_nodes: usize,
    edges: PyReadonlyArray2<'py, i64>,
    labels: PyReadonlyArray1<'py, i64>,
) -> PyResult<Option<f64>> {
    let lbls = read_labels(&labels)?;
    if lbls.len() != n_nodes {
        return Err(PyValueError::new_err(format!(
            "labels length ({}) does not match n_nodes ({n_nodes})",
            lbls.len()
        )));
    }
    let edge_pairs = read_edges(&edges, n_nodes)?;
    Ok(py.allow_threads(|| compute_node_homophily(n_nodes, &edge_pairs, &lbls)))
}

#[pyfunction]
fn adjusted_homophily<'py>(
    py: Python<'py>,
    edges: PyReadonlyArray2<'py, i64>,
    labels: PyReadonlyArray1<'py, i64>,
) -> PyResult<Option<f64>> {
    let lbls = read_labels(&labels)?;
    let edge_pairs = read_edges(&edges, lbls.len())?;
    py.allow_threads(|| compute_adjusted_homophily(&edge_pairs, &lbls))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn label_informativeness<'py>(
    py: Python<'py>,
    edges: PyReadonlyArray2<'py, i64>,
    labels: PyReadonlyArray1<'py, i64>,
) -> PyResult<Option<f64>> {
    let lbls = read_labels(&labels)?;
    let edge_pairs = read_edges(&edges, lbls.len())?;
    py.allow_threads(|| compute_label_informativeness(&edge_pairs, &lbls))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (n_nodes, edges, weights, features, normalized))]
fn dirichlet_energy<'py>(
    py: Python<'py>,
    n_nodes: usize,
    edges: PyReadonlyArray2<'py, i64>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    features: PyReadonlyArray2<'py, f64>,
    normalized: bool,
) -> PyResult<Option<f64>> {
    let edge_pairs = read_edges(&edges, n_nodes)?;
    let shape = features.shape();
    if shape[0] != n_nodes {
        return Err(PyValueError::new_err(format!(
            "features has {} rows but n_nodes={n_nodes}",
            shape[0]
        )));
    }
    let feat_dim = shape[1];
    let flat_feats = features
        .as_slice()
        .map_err(|_| {
            PyValueError::new_err("features must be C-contiguous (call np.ascontiguousarray)")
        })?
        .to_vec();
    let weight_vec = match weights {
        Some(ref w) => Some(
            w.as_slice()
                .map_err(|_| PyValueError::new_err("weights must be C-contiguous"))?
                .to_vec(),
        ),
        None => None,
    };
    py.allow_threads(|| {
        compute_dirichlet_energy(
            n_nodes,
            &edge_pairs,
            weight_vec.as_deref(),
            &flat_feats,
            feat_dim,
            normalized,
        )
    })
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn clustering<'py>(
    py: Python<'py>,
    n_nodes: usize,
    edges: PyReadonlyArray2<'py, i64>,
) -> PyResult<Option<f64>> {
    let edge_pairs = read_edges(&edges, n_nodes)?;
    Ok(py.allow_threads(|| compute_clustering_coefficient(n_nodes, &edge_pairs)))
}

#[pyfunction]
fn transitivity<'py>(
    py: Python<'py>,
    n_nodes: usize,
    edges: PyReadonlyArray2<'py, i64>,
) -> PyResult<Option<f64>> {
    let edge_pairs = read_edges(&edges, n_nodes)?;
    Ok(py.allow_threads(|| compute_transitivity(n_nodes, &edge_pairs)))
}

#[pyfunction]
fn assortativity<'py>(
    py: Python<'py>,
    n_nodes: usize,
    edges: PyReadonlyArray2<'py, i64>,
) -> PyResult<Option<f64>> {
    let edge_pairs = read_edges(&edges, n_nodes)?;
    Ok(py.allow_threads(|| degree_assortativity(n_nodes, &edge_pairs)))
}

#[pyfunction]
fn components<'py>(
    py: Python<'py>,
    n_nodes: usize,
    edges: PyReadonlyArray2<'py, i64>,
) -> PyResult<usize> {
    let edge_pairs = read_edges(&edges, n_nodes)?;
    Ok(py.allow_threads(|| count_components(n_nodes, &edge_pairs)))
}

#[pyfunction]
#[allow(
    clippy::missing_const_for_fn,
    reason = "PyO3 #[pyfunction] wrappers cannot be const fn"
)]
fn density(n_nodes: usize, n_edges: usize) -> Option<f64> {
    graph_density(n_nodes, n_edges)
}

#[pyfunction]
fn attribute_mixing<'py>(
    py: Python<'py>,
    edges: PyReadonlyArray2<'py, i64>,
    labels: PyReadonlyArray1<'py, i64>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let lbls = read_labels(&labels)?;
    let edge_pairs = read_edges(&edges, lbls.len())?;
    let measured = py
        .allow_threads(|| compute_attribute_mixing(&edge_pairs, &lbls))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let Some(m) = measured else {
        return Ok(None);
    };
    let out = PyDict::new(py);
    out.set_item("within", m.within)?;
    out.set_item("random", m.random)?;
    out.set_item("r", m.r)?;
    Ok(Some(out))
}

#[pyfunction]
fn degree_summary<'py>(
    py: Python<'py>,
    n_nodes: usize,
    edges: PyReadonlyArray2<'py, i64>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let edge_pairs = read_edges(&edges, n_nodes)?;
    let summary = py.allow_threads(|| {
        let degs = degree_sequence(n_nodes, &edge_pairs);
        summarise(&degs)
    });
    let Some(s) = summary else {
        return Ok(None);
    };
    let out = PyDict::new(py);
    out.set_item("mean", s.mean)?;
    out.set_item("max", s.max)?;
    out.set_item("p50", s.p50)?;
    out.set_item("p90", s.p90)?;
    out.set_item("p99", s.p99)?;
    out.set_item("gini", s.gini)?;
    Ok(Some(out))
}

#[pyfunction]
fn degree_ks<'py>(
    py: Python<'py>,
    n_nodes_a: usize,
    edges_a: PyReadonlyArray2<'py, i64>,
    n_nodes_b: usize,
    edges_b: PyReadonlyArray2<'py, i64>,
) -> PyResult<Option<f64>> {
    let pairs_a = read_edges(&edges_a, n_nodes_a)?;
    let pairs_b = read_edges(&edges_b, n_nodes_b)?;
    Ok(py.allow_threads(|| {
        let deg_a = degree_sequence(n_nodes_a, &pairs_a);
        let deg_b = degree_sequence(n_nodes_b, &pairs_b);
        ks_distance(&deg_a, &deg_b)
    }))
}

pub fn register<'py>(
    py: Python<'py>,
    parent: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyModule>> {
    let m = PyModule::new(py, "metrics")?;
    m.add_function(wrap_pyfunction!(homophily, &m)?)?;
    m.add_function(wrap_pyfunction!(node_homophily, &m)?)?;
    m.add_function(wrap_pyfunction!(adjusted_homophily, &m)?)?;
    m.add_function(wrap_pyfunction!(label_informativeness, &m)?)?;
    m.add_function(wrap_pyfunction!(dirichlet_energy, &m)?)?;
    m.add_function(wrap_pyfunction!(clustering, &m)?)?;
    m.add_function(wrap_pyfunction!(transitivity, &m)?)?;
    m.add_function(wrap_pyfunction!(assortativity, &m)?)?;
    m.add_function(wrap_pyfunction!(components, &m)?)?;
    m.add_function(wrap_pyfunction!(density, &m)?)?;
    m.add_function(wrap_pyfunction!(attribute_mixing, &m)?)?;
    m.add_function(wrap_pyfunction!(degree_summary, &m)?)?;
    m.add_function(wrap_pyfunction!(degree_ks, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(m)
}
