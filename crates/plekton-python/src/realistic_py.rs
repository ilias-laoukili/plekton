// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! `PyO3` bindings for large-graph realism generators: BTER, Hyperbolic `S^1/H^2`,
//! and AGM / BIGCLAM overlapping communities.

#![allow(
    clippy::needless_pass_by_value,
    reason = "PyO3 hands #[pyfunction] owned values across the boundary"
)]

use ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use plekton::{
    generate_agm_core, generate_bter_core, generate_hyperbolic_core, generate_overlapping_sbm_core,
    SynthGraphError,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyModule};

use crate::edges_py::{pairs_to_array2, to_i64, try_to_i64};

fn map_err(e: SynthGraphError) -> PyErr {
    match e {
        SynthGraphError::Io(io_err) => io_err.into(),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn usize_edges_to_array2(edges: Vec<(usize, usize)>) -> Result<Array2<i64>, SynthGraphError> {
    let pairs = edges
        .into_iter()
        .map(|(u, v)| Ok([try_to_i64(u, "edge source")?, try_to_i64(v, "edge target")?]))
        .collect::<Result<Vec<[i64; 2]>, String>>()
        .map_err(SynthGraphError::GenerationFailed)?;
    pairs_to_array2(pairs).map_err(SynthGraphError::GenerationFailed)
}

#[pyfunction]
#[pyo3(signature = (degree_counts, clustering_by_degree, seed))]
fn generate_bter(
    py: Python<'_>,
    degree_counts: Vec<(usize, usize)>,
    clustering_by_degree: Vec<(usize, f64)>,
    seed: u64,
) -> PyResult<(Bound<'_, PyArray2<i64>>, usize)> {
    let (edges, n_nodes) = py
        .allow_threads(|| {
            let res = generate_bter_core(&degree_counts, &clustering_by_degree, Some(seed))?;
            let arr = usize_edges_to_array2(res.edges)?;
            Ok::<_, SynthGraphError>((arr, res.n_nodes))
        })
        .map_err(map_err)?;
    Ok((edges.into_pyarray(py), n_nodes))
}

type HyperbolicPyOut<'py> = (
    Bound<'py, PyArray2<i64>>,
    Option<Bound<'py, PyArray2<f32>>>,
    f64,
);

#[pyfunction]
#[pyo3(signature = (n_nodes, avg_degree, gamma, temperature, include_coords, seed))]
fn generate_hyperbolic(
    py: Python<'_>,
    n_nodes: usize,
    avg_degree: f64,
    gamma: f64,
    temperature: f64,
    include_coords: bool,
    seed: u64,
) -> PyResult<HyperbolicPyOut<'_>> {
    let (edges, coords, mu) = py
        .allow_threads(|| {
            let res =
                generate_hyperbolic_core(n_nodes, avg_degree, gamma, temperature, Some(seed))?;
            let arr = usize_edges_to_array2(res.edges)?;
            let coords_opt = if include_coords {
                let mut buf = Vec::with_capacity(res.n_nodes * 2);
                for (r, theta) in res.radii.into_iter().zip(res.angles) {
                    #[allow(
                        clippy::cast_possible_truncation,
                        reason = "hyperbolic coordinates are stored as float32 node features x"
                    )]
                    {
                        buf.push(r as f32);
                        buf.push(theta as f32);
                    }
                }
                let mat = Array2::from_shape_vec((res.n_nodes, 2), buf)
                    .map_err(|e| SynthGraphError::GenerationFailed(format!("coords shape: {e}")))?;
                Some(mat)
            } else {
                None
            };
            Ok::<_, SynthGraphError>((arr, coords_opt, res.mu))
        })
        .map_err(map_err)?;
    Ok((
        edges.into_pyarray(py),
        coords.map(|c| c.into_pyarray(py)),
        mu,
    ))
}

type AgmPyOut<'py> = (
    Bound<'py, PyArray2<i64>>,
    Option<Bound<'py, PyArray1<i64>>>,
    Vec<Vec<usize>>,
);

#[pyfunction]
#[pyo3(signature = (n_nodes, community_members, background_prob, seed))]
fn generate_agm(
    py: Python<'_>,
    n_nodes: usize,
    community_members: Vec<Vec<(usize, f64)>>,
    background_prob: f64,
    seed: u64,
) -> PyResult<AgmPyOut<'_>> {
    let (edges, labels, memberships) = py
        .allow_threads(|| {
            let res = generate_agm_core(n_nodes, &community_members, background_prob, Some(seed))?;
            let arr = usize_edges_to_array2(res.edges)?;
            let lbls = res
                .dominant_labels
                .map(|v| Array1::from(v.into_iter().map(to_i64).collect::<Vec<i64>>()));
            Ok::<_, SynthGraphError>((arr, lbls, res.memberships))
        })
        .map_err(map_err)?;
    Ok((
        edges.into_pyarray(py),
        labels.map(|l| l.into_pyarray(py)),
        memberships,
    ))
}

#[pyfunction]
#[pyo3(signature = (
    n_nodes, n_communities, avg_memberships, affiliation_strength, background_prob, seed
))]
fn generate_overlapping_sbm(
    py: Python<'_>,
    n_nodes: usize,
    n_communities: usize,
    avg_memberships: f64,
    affiliation_strength: f64,
    background_prob: f64,
    seed: u64,
) -> PyResult<AgmPyOut<'_>> {
    let (edges, labels, memberships) = py
        .allow_threads(|| {
            let res = generate_overlapping_sbm_core(
                n_nodes,
                n_communities,
                avg_memberships,
                affiliation_strength,
                background_prob,
                Some(seed),
            )?;
            let arr = usize_edges_to_array2(res.edges)?;
            let lbls = res
                .dominant_labels
                .map(|v| Array1::from(v.into_iter().map(to_i64).collect::<Vec<i64>>()));
            Ok::<_, SynthGraphError>((arr, lbls, res.memberships))
        })
        .map_err(map_err)?;
    Ok((
        edges.into_pyarray(py),
        labels.map(|l| l.into_pyarray(py)),
        memberships,
    ))
}

pub fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    parent.add_function(wrap_pyfunction!(generate_bter, parent)?)?;
    parent.add_function(wrap_pyfunction!(generate_hyperbolic, parent)?)?;
    parent.add_function(wrap_pyfunction!(generate_agm, parent)?)?;
    parent.add_function(wrap_pyfunction!(generate_overlapping_sbm, parent)?)?;
    Ok(())
}
