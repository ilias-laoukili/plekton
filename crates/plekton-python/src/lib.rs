// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Python bindings for `plekton`. Thin, zero-copy wrappers over pure-Rust crates.
//!
//! Zero-copy contract:
//!   * Every `Array1<T>` / `Array2<T>` produced here is a fresh owned, C-contiguous
//!     allocation handed to `NumPy` via `IntoPyArray::into_pyarray(py)`, transferring
//!     ownership without copying.
//!   * Never use `to_pyarray_bound` here — it clones.
//!   * Generators hand over their canonical edges as an `(E, 2)` array, built off
//!     the GIL by reusing the core's own `canonical_edges` buffer in place. The
//!     bidirectional `PyG` `edge_index` is derived in Python only when asked for.
//!
//! The compiled module is exposed as `plekton._plekton` and wrapped by
//! `python/plekton/`, where every generator returns a `plekton.Graph`. Seeds are
//! always explicit here: the Python side draws one when the caller passes none.

#![allow(
    clippy::needless_pass_by_value,
    reason = "PyO3 hands #[pyfunction] owned PyReadonly array guards by value"
)]

use std::{collections::BTreeMap, fs};

use ndarray::{Array1, Array2};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use plekton::{
    arrays_to_graph_output_v2, collect_edge_weights, collect_node_features, collect_node_labels,
    generate_ba_core, generate_csbm as generate_csbm_core, generate_from_config_native,
    generate_sbm_core, generate_sbm_from_fit as generate_sbm_from_fit_core, BlockAssignment,
    BlockConnection, CsbmConfig, CsbmCoreResult, DegreeCorrection, GraphOutput, SbmCoreResult,
    SbmFit, SynthGraphError, GRAPH_SCHEMA_ID, GRAPH_SCHEMA_V2_ID, RESERVED_METADATA_KEYS,
};
use pyo3::{exceptions::PyValueError, prelude::*};

mod edges_py;
mod fit_py;
mod graph_sparsify_py;
mod interrupt;
mod metrics_py;
mod mixing_py;
mod null_py;
mod realistic_py;
mod temporal_py;

use edges_py::{pairs_to_array2, read_labels, to_i64, try_to_i64};

pub(crate) fn err(e: SynthGraphError) -> PyErr {
    match e {
        SynthGraphError::Io(io_err) => io_err.into(),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn write_atomic(path: &str, content: &str) -> std::io::Result<()> {
    use std::io::Write;
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);
    let target = Path::new(path);
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let pid = std::process::id();
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".plekton-json-{pid}-{seq}.tmp"));
    let write_res = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .and_then(|mut file| {
            file.write_all(content.as_bytes())?;
            file.sync_all()
        });
    if let Err(io_err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(io_err);
    }
    if let Err(io_err) = fs::rename(&tmp, target) {
        let _ = fs::remove_file(&tmp);
        return Err(io_err);
    }
    Ok(())
}

/// `(edges [E, 2], labels [N], effective_h)`; `effective_h` is `None` without edges.
type SbmArrays<'py> = (
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray1<i64>>,
    Option<f64>,
);

/// `(edges [E, 2], x [N, F], labels [N], effective_h)`; `effective_h` is `None`
/// without edges.
type CsbmArrays<'py> = (
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<i64>>,
    Option<f64>,
);

/// `(edges [E, 2], optional labels [N], optional x [N, F], optional weights [E], directed, metadata JSON)`.
type GraphArrays<'py> = (
    Bound<'py, PyArray2<i64>>,
    Option<Bound<'py, PyArray1<i64>>>,
    Option<Bound<'py, PyArray2<f64>>>,
    Option<Bound<'py, PyArray1<f64>>>,
    bool,
    String,
);

/// The owned arrays [`json_to_graph`] builds without the GIL.
type ParsedGraph = (
    Array2<i64>,
    Option<Array1<i64>>,
    Option<Array2<f64>>,
    Option<Array1<f64>>,
    bool,
    String,
);

/// Canonical `(u, v)` pairs as a C-contiguous `(E, 2)` array.
///
/// Each `(i64, i64)` becomes an `[i64; 2]` in the same allocation (identical size
/// and alignment, so the collection happens in place), then the spare capacity left
/// by the sampler's growth is released. The array holds exactly 16 bytes per edge,
/// and no second edge buffer ever coexists with the first.
fn canonical_edges_array(edges: Vec<(i64, i64)>) -> Result<Array2<i64>, SynthGraphError> {
    let pairs = edges.into_iter().map(<[i64; 2]>::from).collect();
    pairs_to_array2(pairs).map_err(SynthGraphError::GenerationFailed)
}

/// Community labels as `int64`, converted in place (`usize` and `i64` share a layout).
fn labels_array(labels: Vec<usize>) -> Array1<i64> {
    Array1::from(labels.into_iter().map(to_i64).collect::<Vec<i64>>())
}

/// Output of an SBM-family generator, converted without the GIL.
struct SbmOwned {
    edges: Array2<i64>,
    labels: Array1<i64>,
    effective_h: Option<f64>,
}

impl SbmOwned {
    fn from_result(result: SbmCoreResult) -> Result<Self, SynthGraphError> {
        let SbmCoreResult {
            canonical_edges,
            labels,
            effective_h,
            ..
        } = result;
        Ok(Self {
            edges: canonical_edges_array(canonical_edges)?,
            labels: labels_array(labels),
            effective_h,
        })
    }

    fn into_py(self, py: Python<'_>) -> SbmArrays<'_> {
        (
            self.edges.into_pyarray(py),
            self.labels.into_pyarray(py),
            self.effective_h,
        )
    }
}

// ─── Synthetic graph generators ──────────────────────────────────────────────

/// SBM / DC-SBM: returns `(edges [E, 2], labels [N], effective_h)`.
#[pyfunction]
#[pyo3(signature = (n_nodes, n_communities, p_in, p_out, theta_exponent, seed))]
fn generate_sbm(
    py: Python<'_>,
    n_nodes: usize,
    n_communities: usize,
    p_in: f64,
    p_out: f64,
    theta_exponent: Option<f64>,
    seed: u64,
) -> PyResult<SbmArrays<'_>> {
    let owned = py
        .allow_threads(|| {
            generate_sbm_core(
                n_nodes,
                n_communities,
                p_in,
                p_out,
                theta_exponent,
                Some(seed),
            )
            .and_then(SbmOwned::from_result)
        })
        .map_err(err)?;
    Ok(owned.into_py(py))
}

/// Fitted SBM / DC-SBM: returns `(edges [E, 2], labels [N], effective_h)`.
#[pyfunction]
#[pyo3(signature = (n_nodes, block_sizes, b_matrix, theta, seed))]
fn generate_sbm_from_fit<'py>(
    py: Python<'py>,
    n_nodes: usize,
    block_sizes: Vec<usize>,
    b_matrix: PyReadonlyArray2<'py, f64>,
    theta: Option<PyReadonlyArray1<'py, f64>>,
    seed: u64,
) -> PyResult<SbmArrays<'py>> {
    let k = block_sizes.len();
    if b_matrix.shape() != [k, k] {
        return Err(PyValueError::new_err(format!(
            "b_matrix must have shape ({k}, {k}), got {:?}",
            b_matrix.shape()
        )));
    }
    let b_slice = b_matrix
        .as_slice()
        .map_err(|_| PyValueError::new_err("b_matrix must be C-contiguous"))?;
    let theta_vec: Option<Vec<f64>> = match theta {
        Some(ref arr) => Some(
            arr.as_slice()
                .map_err(|_| PyValueError::new_err("theta must be C-contiguous"))?
                .to_vec(),
        ),
        None => None,
    };
    let b_vec = b_slice.to_vec();

    let owned = py
        .allow_threads(move || {
            let dc = theta_vec
                .as_deref()
                .map_or(DegreeCorrection::Off, DegreeCorrection::Supplied);
            let fit = SbmFit {
                assignment: BlockAssignment::Sizes(&block_sizes),
                connection: BlockConnection::Matrix(&b_vec),
                degree_correction: dc,
            };
            generate_sbm_from_fit_core(n_nodes, &fit, Some(seed)).and_then(SbmOwned::from_result)
        })
        .map_err(err)?;
    Ok(owned.into_py(py))
}

/// Barabási–Albert: returns `(edges [E, 2], labels [N], effective_h)`.
#[pyfunction]
#[pyo3(signature = (n_nodes, m, m0, n_communities, seed))]
fn generate_ba(
    py: Python<'_>,
    n_nodes: usize,
    m: usize,
    m0: Option<usize>,
    n_communities: usize,
    seed: u64,
) -> PyResult<SbmArrays<'_>> {
    let initial = m0.unwrap_or(m);
    let owned = py
        .allow_threads(|| {
            generate_ba_core(n_nodes, m, initial, n_communities, Some(seed))
                .and_then(SbmOwned::from_result)
        })
        .map_err(err)?;
    Ok(owned.into_py(py))
}

/// cSBM: returns `(edges [E, 2], x [N, F], labels [N], effective_h)`.
#[pyfunction]
#[pyo3(signature = (
    n_nodes, n_communities, homophily, avg_degree, feat_dim, mu,
    feature_dist, class_weights, theta_exponent,
    p_triangle, feat_noise_ratio, ensure_connected,
    p_in_override, p_out_override, b_matrix,
    centroids, covariance, seed
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches the cSBM keyword surface directly across the PyO3 boundary"
)]
fn generate_csbm<'py>(
    py: Python<'py>,
    n_nodes: usize,
    n_communities: usize,
    homophily: f64,
    avg_degree: f64,
    feat_dim: usize,
    mu: f64,
    feature_dist: &str,
    class_weights: Option<Vec<f64>>,
    theta_exponent: Option<f64>,
    p_triangle: f64,
    feat_noise_ratio: f64,
    ensure_connected: bool,
    p_in_override: Option<f64>,
    p_out_override: Option<f64>,
    b_matrix: Option<Vec<f64>>,
    centroids: Option<Vec<f64>>,
    covariance: Option<Vec<f64>>,
    seed: u64,
) -> PyResult<CsbmArrays<'py>> {
    let fd = feature_dist.to_owned();
    let (edges, x, labels, effective_h) = py
        .allow_threads(move || {
            let cfg = CsbmConfig {
                n_nodes,
                n_communities,
                homophily,
                avg_degree,
                feat_dim,
                mu,
                feature_dist: &fd,
                class_weights: class_weights.as_deref(),
                theta_exponent,
                p_triangle,
                feat_noise_ratio,
                ensure_connected,
                p_in_override,
                p_out_override,
                b_matrix: b_matrix.as_deref(),
                centroids_override: centroids.as_deref(),
                covariance: covariance.as_deref(),
                seed: Some(seed),
            };
            let CsbmCoreResult {
                canonical_edges,
                labels,
                x_flat,
                effective_h,
                n_nodes,
                feat_dim,
            } = generate_csbm_core(&cfg)?;
            let edges = canonical_edges_array(canonical_edges)?;
            let x = Array2::from_shape_vec((n_nodes, feat_dim), x_flat)
                .map_err(|error| SynthGraphError::Feature(format!("x shape error: {error}")))?;
            Ok::<_, SynthGraphError>((edges, x, labels_array(labels), effective_h))
        })
        .map_err(err)?;

    Ok((
        edges.into_pyarray(py),
        x.into_pyarray(py),
        labels.into_pyarray(py),
        effective_h,
    ))
}

// ─── JSON output ─────────────────────────────────────────────────────────────

/// Serialises a graph into canonical `plekton.graph/v2` JSON, optionally
/// writing the document to `path`.
#[pyfunction]
#[pyo3(signature = (
    edge_index,
    n_nodes,
    labels=None,
    x=None,
    path=None,
    weights=None,
    directed=false,
    seed=None,
    metadata_json=None,
))]
#[allow(
    clippy::too_many_arguments,
    reason = "matches the Python to_json surface across the PyO3 boundary"
)]
fn graph_to_json<'py>(
    py: Python<'py>,
    edge_index: PyReadonlyArray2<'py, i64>,
    n_nodes: usize,
    labels: Option<PyReadonlyArray1<'py, i64>>,
    x: Option<PyReadonlyArray2<'py, f64>>,
    path: Option<&str>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    directed: bool,
    seed: Option<u64>,
    metadata_json: Option<&str>,
) -> PyResult<String> {
    let ei_view = edge_index.as_array();
    if ei_view.nrows() != 2 {
        return Err(PyValueError::new_err(format!(
            "edge_index must have shape (2, E), got ({}, {})",
            ei_view.nrows(),
            ei_view.ncols()
        )));
    }
    let m = ei_view.ncols();
    let mut raw_edges: Vec<(i64, i64)> = Vec::with_capacity(m);
    for col in 0..m {
        raw_edges.push((ei_view[[0, col]], ei_view[[1, col]]));
    }

    let labels_usize: Option<Vec<usize>> = labels.as_ref().map(read_labels).transpose()?;
    let weights_vec: Option<Vec<f64>> = weights
        .as_ref()
        .map(|arr| arr.as_array().iter().copied().collect());

    let x_owned: Option<(Vec<f64>, usize)> = match x {
        Some(ref arr) => {
            let x_view = arr.as_array();
            let feat_dim = x_view.ncols();
            if x_view.nrows() != n_nodes {
                return Err(PyValueError::new_err(format!(
                    "x has {} rows but n_nodes={n_nodes}",
                    x_view.nrows()
                )));
            }
            let flat: Vec<f64> = x_view.iter().copied().collect();
            Some((flat, feat_dim))
        }
        None => None,
    };

    let path_owned = path.map(str::to_owned);
    py.allow_threads(move || {
        let x_ref = x_owned
            .as_ref()
            .map(|(flat, feat_dim)| (flat.as_slice(), *feat_dim));
        if !directed && weights_vec.is_none() {
            // Validate endpoints & forbid self-loops before canonicalising so
            // invalid pairs like (-5, -5) or (999, 999) are never silently dropped.
            let bound = i64::try_from(n_nodes).unwrap_or(i64::MAX);
            for edge in &mut raw_edges {
                if edge.0 < 0 || edge.1 < 0 {
                    return Err(SynthGraphError::InvalidParameter(format!(
                        "edge ({}, {}) must have non-negative endpoints",
                        edge.0, edge.1
                    )));
                }
                if edge.0 >= bound || edge.1 >= bound {
                    return Err(SynthGraphError::InvalidParameter(format!(
                        "edge ({}, {}) out of bounds for n_nodes={n_nodes}",
                        edge.0, edge.1
                    )));
                }
                if edge.0 == edge.1 {
                    return Err(SynthGraphError::InvalidParameter(format!(
                        "edge ({}, {}) is a self-loop",
                        edge.0, edge.1
                    )));
                }
                if edge.0 > edge.1 {
                    std::mem::swap(&mut edge.0, &mut edge.1);
                }
            }
            raw_edges.sort_unstable();
            raw_edges.dedup();
        }
        let mut graph = arrays_to_graph_output_v2(
            n_nodes,
            &raw_edges,
            labels_usize.as_deref(),
            x_ref,
            weights_vec.as_deref(),
            directed,
            seed,
        )?;
        if let Some(metadata_json) = metadata_json {
            attach_extra_metadata(&mut graph, metadata_json)?;
        }
        let json = serde_json::to_string_pretty(&graph).map_err(SynthGraphError::Serialization)?;
        if let Some(out_path) = path_owned {
            write_atomic(&out_path, &json).map_err(SynthGraphError::Io)?;
        }
        Ok(json)
    })
    .map_err(err)
}

/// Copy a graph's own metadata, a JSON object, into `graph.metadata.extra`.
///
/// Keys with a field of their own are the writer's to fill and are left out,
/// except a string `feature_schema`, which fills its field.
fn attach_extra_metadata(
    graph: &mut GraphOutput,
    metadata_json: &str,
) -> Result<(), SynthGraphError> {
    let mut extra: BTreeMap<String, serde_json::Value> = serde_json::from_str(metadata_json)?;
    match extra.remove("feature_schema") {
        None | Some(serde_json::Value::Null) => {}
        Some(serde_json::Value::String(name)) => graph.metadata.feature_schema = Some(name),
        Some(other) => {
            return Err(SynthGraphError::InvalidParameter(format!(
                "metadata feature_schema must be a string, got {other}"
            )));
        }
    }
    extra.retain(|key, _| !RESERVED_METADATA_KEYS.contains(&key.as_str()));
    graph.metadata.extra = extra;
    Ok(())
}

// ─── JSON input ──────────────────────────────────────────────────────────────

/// Parses canonical `plekton.graph/v1` or `plekton.graph/v2` JSON into
/// `(edges [E, 2], optional labels [N], optional x [N, F], optional weights [E],
/// directed, metadata JSON)`.
#[pyfunction]
#[pyo3(signature = (json_str))]
fn json_to_graph<'py>(py: Python<'py>, json_str: &str) -> PyResult<GraphArrays<'py>> {
    let (edges, labels, x, weights, directed, metadata) = py
        .allow_threads(|| parse_graph_json(json_str))
        .map_err(PyValueError::new_err)?;
    Ok((
        edges.into_pyarray(py),
        labels.map(|arr| arr.into_pyarray(py)),
        x.map(|arr| arr.into_pyarray(py)),
        weights.map(|arr| arr.into_pyarray(py)),
        directed,
        metadata,
    ))
}

fn parse_graph_json(json_str: &str) -> Result<ParsedGraph, String> {
    let mut graph: GraphOutput =
        serde_json::from_str(json_str).map_err(|error| format!("JSON parse error: {error}"))?;
    // Only v1's deprecated `clustering_coeff` can land here; it is ignored on read.
    graph
        .metadata
        .extra
        .retain(|key, _| !RESERVED_METADATA_KEYS.contains(&key.as_str()));
    let is_v1 = match graph.metadata.schema.as_str() {
        GRAPH_SCHEMA_ID => true,
        GRAPH_SCHEMA_V2_ID => false,
        other => {
            return Err(format!(
                "unsupported schema '{other}'; expected '{GRAPH_SCHEMA_ID}' or '{GRAPH_SCHEMA_V2_ID}'"
            ));
        }
    };
    if graph.nodes.len() != graph.metadata.n_nodes {
        return Err(format!(
            "metadata.n_nodes is {}, but nodes list has {} entries",
            graph.metadata.n_nodes,
            graph.nodes.len()
        ));
    }
    if graph.edges.len() != graph.metadata.n_edges {
        return Err(format!(
            "metadata.n_edges is {}, but edges list has {} entries",
            graph.metadata.n_edges,
            graph.edges.len()
        ));
    }
    if is_v1 && graph.metadata.directed == Some(true) {
        return Err("plekton.graph/v1 does not support directed graphs".to_owned());
    }
    // Labels and features are indexed by position, so a node listed out of order
    // would silently take another node's row.
    if let Some((position, node)) = graph
        .nodes
        .iter()
        .enumerate()
        .find(|(position, node)| node.id != *position)
    {
        return Err(format!(
            "node at position {position} has id {}: {} lists nodes as ids 0..n_nodes, in order",
            node.id, graph.metadata.schema
        ));
    }
    let x = collect_node_features(&graph.nodes)
        .map_err(|error| error.to_string())?
        .map(|(feat_dim, flat)| {
            if flat.iter().any(|v| !v.is_finite()) {
                return Err("x contains non-finite feature values".to_owned());
            }
            Array2::from_shape_vec((graph.nodes.len(), feat_dim), flat)
                .map_err(|error| format!("x shape error: {error}"))
        })
        .transpose()?;
    let weights_vec = collect_edge_weights(&graph.edges, graph.metadata.weighted)
        .map_err(|error| error.to_string())?;
    if is_v1 && weights_vec.is_some() {
        return Err("plekton.graph/v1 does not support edge weights".to_owned());
    }
    let directed = if is_v1 {
        false
    } else {
        graph.metadata.directed.unwrap_or(false)
    };
    let metadata =
        serde_json::to_string(&graph.metadata).map_err(|error| format!("metadata: {error}"))?;

    let labels_opt = collect_node_labels(&graph.nodes).map_err(|error| error.to_string())?;
    if is_v1 && !graph.nodes.is_empty() && labels_opt.is_none() {
        return Err("plekton.graph/v1 requires a community label on every node".to_owned());
    }
    let labels = match labels_opt {
        Some(vec) => Some(Array1::from(
            vec.into_iter()
                .map(|c| try_to_i64(c, "community label"))
                .collect::<Result<Vec<i64>, String>>()?,
        )),
        None if is_v1 => Some(Array1::from(Vec::<i64>::new())),
        None => None,
    };

    let n_nodes = graph.nodes.len();
    let GraphOutput { edges, .. } = graph;
    let edges = validate_json_edges(
        edges.into_iter().map(|e| (e.source, e.target)),
        n_nodes,
        directed,
    )?;
    let weights = weights_vec.map(Array1::from);
    Ok((edges, labels, x, weights, directed, metadata))
}

fn validate_json_edges(
    edges: impl ExactSizeIterator<Item = (usize, usize)>,
    n_nodes: usize,
    directed: bool,
) -> Result<Array2<i64>, String> {
    let mut seen: std::collections::HashSet<(usize, usize)> =
        std::collections::HashSet::with_capacity(edges.len());
    let pairs = edges
        .map(|(source, target)| {
            if source >= n_nodes || target >= n_nodes {
                return Err(format!(
                    "edge ({source}, {target}) references a node outside 0..{n_nodes}"
                ));
            }
            if source == target {
                return Err(format!("self-loop ({source}, {target}) is not allowed"));
            }
            if !directed && source > target {
                return Err(format!(
                    "undirected edge ({source}, {target}) is not canonical (expected source < target)"
                ));
            }
            if !seen.insert((source, target)) {
                return Err(format!(
                    "duplicate edge ({source}, {target}) is not allowed"
                ));
            }
            Ok([
                try_to_i64(source, "edge source")?,
                try_to_i64(target, "edge target")?,
            ])
        })
        .collect::<Result<Vec<[i64; 2]>, String>>()?;
    pairs_to_array2(pairs)
}

// ─── Config-driven dispatch ──────────────────────────────────────────────────

#[pyfunction]
#[pyo3(signature = (config_json))]
fn generate_from_config(py: Python<'_>, config_json: &str) -> PyResult<String> {
    py.allow_threads(|| generate_from_config_native(config_json))
        .map_err(err)
}

// ─── Module registration ─────────────────────────────────────────────────────

#[pymodule]
#[allow(
    clippy::used_underscore_items,
    reason = "PyO3 module name matches private Python extension _plekton"
)]
fn _plekton(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(generate_sbm, m)?)?;
    m.add_function(wrap_pyfunction!(generate_sbm_from_fit, m)?)?;
    m.add_function(wrap_pyfunction!(generate_ba, m)?)?;
    m.add_function(wrap_pyfunction!(generate_csbm, m)?)?;
    m.add_function(wrap_pyfunction!(graph_to_json, m)?)?;
    m.add_function(wrap_pyfunction!(json_to_graph, m)?)?;
    m.add_function(wrap_pyfunction!(generate_from_config, m)?)?;
    // EventGraph.to_snapshot_graph refuses more windows than this before building any.
    m.add("MAX_SNAPSHOTS", plekton::MAX_SNAPSHOTS)?;

    mixing_py::register(m)?;
    realistic_py::register(m)?;
    graph_sparsify_py::register(py, m)?;
    fit_py::register(py, m)?;
    metrics_py::register(py, m)?;
    null_py::register(py, m)?;
    temporal_py::register(py, m)?;

    Ok(())
}
