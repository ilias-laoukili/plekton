// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! `plekton.sparsify` bindings — edge scoring & graph sparsification.

#![allow(
    clippy::needless_pass_by_value,
    reason = "PyO3 hands #[pyfunction] owned PyReadonly array guards by value"
)]

use ndarray::Array1;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use plekton_sparsify::{
    approx_er_scores, approx_er_scores_weighted, disparity_filter as disparity_select,
    metric_backbone as backbone_select, proximity_to_distance_with, score_edges, sparsify,
    sparsify_spectral, ApproxErConfig, Guard, Metric, MultipleTestingCorrection,
    ProximityTransform, SparsifyError, SpectralMode, Strategy,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyModule, Bound};

use crate::edges_py::read_edges;

fn map_err(error: &SparsifyError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn read_features(
    features: &PyReadonlyArray2<'_, f32>,
    n_nodes: usize,
) -> PyResult<(Vec<f32>, usize)> {
    let shape = features.shape();
    if shape[0] != n_nodes {
        return Err(PyValueError::new_err(format!(
            "features has {} rows but n_nodes={n_nodes}",
            shape[0]
        )));
    }
    let feat_dim = shape[1];
    if feat_dim == 0 {
        return Err(PyValueError::new_err("feat_dim must be non-zero"));
    }
    let flat = features
        .as_slice()
        .map_err(|_| {
            PyValueError::new_err("features must be C-contiguous (call np.ascontiguousarray)")
        })?
        .to_vec();
    Ok((flat, feat_dim))
}

#[pyfunction]
#[pyo3(signature = (edges, n_nodes, metric, features))]
fn similarity_scores<'py>(
    py: Python<'py>,
    edges: PyReadonlyArray2<'py, i64>,
    n_nodes: usize,
    metric: &str,
    features: Option<PyReadonlyArray2<'py, f32>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let metric = match metric {
        "jaccard" => Metric::Jaccard,
        "adamic_adar" => Metric::AdamicAdar,
        "degree_product" => Metric::DegreeProduct,
        "feature_cosine" => Metric::FeatureCosine,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown metric '{other}' (expected jaccard, adamic_adar, degree_product, feature_cosine)"
            )));
        }
    };

    let edge_pairs = read_edges(&edges, n_nodes)?;
    let features = match features {
        Some(ref f) => Some(read_features(f, n_nodes)?),
        None => None,
    };
    let scores = py
        .allow_threads(|| {
            score_edges(
                metric,
                n_nodes,
                &edge_pairs,
                features.as_ref().map(|(flat, dim)| (flat.as_slice(), *dim)),
                // A `plekton.Graph` holds no self-loop, so the policy cannot change a score.
                true,
            )
        })
        .map_err(|e| map_err(&e))?;

    Ok(Array1::from(scores).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (edges, n_nodes, epsilon, seed, max_dim))]
fn approx_effective_resistance<'py>(
    py: Python<'py>,
    edges: PyReadonlyArray2<'py, i64>,
    n_nodes: usize,
    epsilon: f64,
    seed: u64,
    max_dim: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let edge_pairs = read_edges(&edges, n_nodes)?;
    let config = ApproxErConfig {
        epsilon,
        seed,
        max_dim,
        ..ApproxErConfig::default()
    };
    let scores = py
        .allow_threads(|| approx_er_scores(n_nodes, &edge_pairs, &config))
        .map_err(|e| map_err(&e))?;
    Ok(Array1::from(scores).into_pyarray(py))
}

type ApproxErPyOutput<'py> = (
    Bound<'py, PyArray1<f64>>,
    Option<f64>,
    bool,
    usize,
    usize,
    usize,
);

#[pyfunction]
#[pyo3(signature = (edges, n_nodes, weights, epsilon, seed, max_dim, max_cg_iters, cg_tol))]
#[allow(
    clippy::too_many_arguments,
    reason = "flat PyO3 binding mirroring ApproxErConfig + optional weights"
)]
fn approx_effective_resistance_weighted<'py>(
    py: Python<'py>,
    edges: PyReadonlyArray2<'py, i64>,
    n_nodes: usize,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    epsilon: f64,
    seed: u64,
    max_dim: Option<usize>,
    max_cg_iters: usize,
    cg_tol: f64,
) -> PyResult<ApproxErPyOutput<'py>> {
    let edge_pairs = read_edges(&edges, n_nodes)?;
    let weight_vec = match weights {
        Some(ref w) => Some(
            w.as_slice()
                .map_err(|_| PyValueError::new_err("weights must be C-contiguous"))?
                .to_vec(),
        ),
        None => None,
    };
    let config = ApproxErConfig {
        epsilon,
        seed,
        max_cg_iters,
        cg_tol,
        max_dim,
    };
    let out = py
        .allow_threads(|| {
            approx_er_scores_weighted(n_nodes, &edge_pairs, weight_vec.as_deref(), &config)
        })
        .map_err(|e| map_err(&e))?;
    let diag = out.diagnostics;
    Ok((
        Array1::from(out.scores).into_pyarray(py),
        out.total_effective_resistance,
        diag.converged,
        diag.unconverged_cols,
        diag.max_iters_reached,
        diag.projection_dim,
    ))
}

type SpectralPyOutput<'py> = (
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<f64>>,
    bool,
    usize,
    usize,
    usize,
);

#[pyfunction]
#[pyo3(signature = (
    edges, n_nodes, weights, retention_ratio, mode, num_samples,
    epsilon, seed, max_dim, max_cg_iters, cg_tol
))]
#[allow(
    clippy::too_many_arguments,
    reason = "flat PyO3 binding for Spielman–Srivastava spectral sparsification"
)]
fn spectral_sparsify<'py>(
    py: Python<'py>,
    edges: PyReadonlyArray2<'py, i64>,
    n_nodes: usize,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    retention_ratio: f64,
    mode: &str,
    num_samples: Option<usize>,
    epsilon: f64,
    seed: u64,
    max_dim: Option<usize>,
    max_cg_iters: usize,
    cg_tol: f64,
) -> PyResult<SpectralPyOutput<'py>> {
    let edge_pairs = read_edges(&edges, n_nodes)?;
    let weight_vec = match weights {
        Some(ref w) => Some(
            w.as_slice()
                .map_err(|_| PyValueError::new_err("weights must be C-contiguous"))?
                .to_vec(),
        ),
        None => None,
    };
    let spectral_mode = match mode {
        "independent" => {
            if num_samples.is_some() {
                return Err(PyValueError::new_err(
                    "num_samples is only valid when mode='with_replacement'",
                ));
            }
            SpectralMode::Independent
        }
        "with_replacement" => SpectralMode::WithReplacement { num_samples },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown mode '{other}' (expected independent, with_replacement)"
            )));
        }
    };
    let config = ApproxErConfig {
        epsilon,
        seed,
        max_cg_iters,
        cg_tol,
        max_dim,
    };
    let res = py
        .allow_threads(|| {
            sparsify_spectral(
                n_nodes,
                &edge_pairs,
                weight_vec.as_deref(),
                retention_ratio,
                spectral_mode,
                &config,
            )
        })
        .map_err(|e| map_err(&e))?;
    let diag = res.diagnostics;
    Ok((
        Array1::from(res.kept_mask).into_pyarray(py),
        Array1::from(res.kept_weights).into_pyarray(py),
        diag.converged,
        diag.unconverged_cols,
        diag.max_iters_reached,
        diag.projection_dim,
    ))
}

type DisparityPyOutput<'py> = (
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

#[pyfunction]
#[pyo3(signature = (edges, n_nodes, weights, alpha, correction))]
fn disparity_filter<'py>(
    py: Python<'py>,
    edges: PyReadonlyArray2<'py, i64>,
    n_nodes: usize,
    weights: PyReadonlyArray1<'py, f64>,
    alpha: f64,
    correction: &str,
) -> PyResult<DisparityPyOutput<'py>> {
    let edge_pairs = read_edges(&edges, n_nodes)?;
    let weight_vec = weights
        .as_slice()
        .map_err(|_| PyValueError::new_err("weights must be C-contiguous"))?
        .to_vec();
    let corr = match correction {
        "none" => MultipleTestingCorrection::None,
        "bonferroni" => MultipleTestingCorrection::Bonferroni,
        "bh" => MultipleTestingCorrection::BenjaminiHochberg,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown correction '{other}' (expected none, bonferroni, bh)"
            )));
        }
    };
    let res = py
        .allow_threads(|| disparity_select(n_nodes, &edge_pairs, &weight_vec, alpha, corr))
        .map_err(|e| map_err(&e))?;
    Ok((
        Array1::from(res.kept_mask).into_pyarray(py),
        Array1::from(res.p_values).into_pyarray(py),
        Array1::from(res.adjusted_p_values).into_pyarray(py),
    ))
}

#[pyfunction]
#[pyo3(signature = (
    edges, n_nodes, scores, strategy, retention_ratio,
    keep_lowest, min_per_node, seed, guard
))]
#[allow(
    clippy::too_many_arguments,
    reason = "one flat call surface per strategy family"
)]
fn select_mask<'py>(
    py: Python<'py>,
    edges: PyReadonlyArray2<'py, i64>,
    n_nodes: usize,
    scores: PyReadonlyArray1<'py, f64>,
    strategy: &str,
    retention_ratio: f64,
    keep_lowest: bool,
    min_per_node: usize,
    seed: u64,
    guard: &str,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let edge_pairs = read_edges(&edges, n_nodes)?;
    let score_vec = scores
        .as_slice()
        .map_err(|_| PyValueError::new_err("scores must be C-contiguous"))?
        .to_vec();

    let selection = match strategy {
        "threshold" => Strategy::Threshold {
            retention_ratio,
            keep_lowest,
        },
        "degree_aware" => Strategy::DegreeAware {
            retention_ratio,
            min_per_node,
        },
        "sampled" => Strategy::Sampled {
            retention_ratio,
            seed,
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown strategy '{other}' (expected threshold, degree_aware, sampled)"
            )));
        }
    };
    let guard = match guard {
        "none" => Guard::Off,
        "isolates" => Guard::Isolates,
        "forest" => Guard::Forest,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown guard '{other}' (expected none, isolates, forest)"
            )));
        }
    };

    let result = py
        .allow_threads(|| sparsify(n_nodes, &edge_pairs, &score_vec, &selection, guard))
        .map_err(|e| map_err(&e))?;

    Ok(Array1::from(result.kept_mask).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (edges, n_nodes, distances, epsilon, distances_are_similarity, similarity_transform = "linear"))]
fn metric_backbone_mask<'py>(
    py: Python<'py>,
    edges: PyReadonlyArray2<'py, i64>,
    n_nodes: usize,
    distances: PyReadonlyArray1<'py, f64>,
    epsilon: f64,
    distances_are_similarity: bool,
    similarity_transform: &str,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let edge_pairs = read_edges(&edges, n_nodes)?;
    let raw = distances
        .as_slice()
        .map_err(|_| PyValueError::new_err("distances must be C-contiguous"))?
        .to_vec();
    let transform = match similarity_transform {
        "linear" => ProximityTransform::Linear,
        "inverse" => ProximityTransform::Inverse,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown similarity_transform '{other}' (expected linear, inverse)"
            )));
        }
    };

    let result = py
        .allow_threads(|| {
            let owned;
            let weights: &[f64] = if distances_are_similarity {
                owned = proximity_to_distance_with(&raw, transform)?;
                &owned
            } else {
                &raw
            };
            backbone_select(n_nodes, &edge_pairs, weights, epsilon)
        })
        .map_err(|e| map_err(&e))?;

    Ok(Array1::from(result.kept_mask).into_pyarray(py))
}

pub fn register<'py>(
    py: Python<'py>,
    parent: &Bound<'py, PyModule>,
) -> PyResult<Bound<'py, PyModule>> {
    let m = PyModule::new(py, "sparsify")?;
    m.add_function(wrap_pyfunction!(similarity_scores, &m)?)?;
    m.add_function(wrap_pyfunction!(approx_effective_resistance, &m)?)?;
    m.add_function(wrap_pyfunction!(approx_effective_resistance_weighted, &m)?)?;
    m.add_function(wrap_pyfunction!(select_mask, &m)?)?;
    m.add_function(wrap_pyfunction!(metric_backbone_mask, &m)?)?;
    m.add_function(wrap_pyfunction!(spectral_sparsify, &m)?)?;
    m.add_function(wrap_pyfunction!(disparity_filter, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(m)
}
