// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Serializable graph DTOs (the JSON contract) and the pure-Rust generator
//! result types shared by the JSON and `PyG` output paths.

use std::collections::BTreeMap;

use plekton_metrics::skipped::SkippedMetric;
use serde::{Deserialize, Serialize};

// JSON output structs — canonical graph-JSON contract: metadata / nodes / edges

/// Format id of the legacy `v1` graph JSON, which is still read but no longer
/// written.
///
/// The external contract is `schemas/graph.schema.json`.
pub const GRAPH_SCHEMA_ID: &str = "plekton.graph/v1";

/// Format id stamped into every `v2` graph JSON's `metadata.schema`.
///
/// The external contract is `schemas/graph.v2.schema.json`.
pub const GRAPH_SCHEMA_V2_ID: &str = "plekton.graph/v2";

/// `SemVer` string of the `plekton` crate, written as `metadata.plekton_version`
/// on `v2` exports for provenance (never used to gate read compatibility).
pub const PLEKTON_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Metadata keys with a meaning fixed by the graph-JSON contract: the named
/// [`Metadata`] fields, plus `v1`'s deprecated `clustering_coeff` alias of
/// `transitivity_global`.
///
/// [`Metadata::extra`] never carries them: each has its own field, set by the
/// writer from the graph itself, and readers drop `clustering_coeff`.
pub const RESERVED_METADATA_KEYS: [&str; 17] = [
    "schema",
    "plekton_version",
    "n_nodes",
    "n_edges",
    "directed",
    "weighted",
    "seed",
    "homophily",
    "avg_degree_actual",
    "n_components",
    "transitivity_global",
    "clustering_mean_local",
    "metrics_skipped",
    "density",
    "assortativity",
    "feature_schema",
    "clustering_coeff",
];

/// Serde default: files written before the tag existed read as `v1`.
fn graph_schema_id() -> String {
    GRAPH_SCHEMA_ID.to_string()
}

/// Graph-level statistics serialised in the JSON metadata block.
#[derive(Serialize, Deserialize, Clone)]
pub struct Metadata {
    /// Graph-JSON format id ([`GRAPH_SCHEMA_ID`] or [`GRAPH_SCHEMA_V2_ID`]).
    #[serde(default = "graph_schema_id")]
    pub schema: String,
    /// `SemVer` string of the `plekton` producer (`v2` exports; provenance only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plekton_version: Option<String>,
    /// Number of nodes in the generated graph.
    pub n_nodes: usize,
    /// Number of canonical edges (or arcs, when `directed == Some(true)`).
    pub n_edges: usize,
    /// Whether edges are directed arcs (`v2` exports; `None` in `v1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub directed: Option<bool>,
    /// Whether every edge carries a positive finite weight (`v2` exports; `None` in `v1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weighted: Option<bool>,
    /// Optional PRNG seed recorded by a generator (`v2` exports).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Effective homophily — the fraction of edges whose endpoints share a
    /// community label. Differs from the *requested* homophily because of
    /// rounding when block sizes are unequal.
    ///
    /// Always serialised; `None` (JSON `null`) when it is undefined — the graph
    /// has no edges, or carries no labels at all (every node then written in
    /// community `0`) — with a `metrics_skipped` entry saying which. A single
    /// community is a labelling, and gives `1.0`.
    pub homophily: Option<f64>,
    /// Mean degree across all nodes (`2 · n_edges / n_nodes`).
    ///
    /// `None`, and not serialised, for a graph with no node, with a
    /// `metrics_skipped` entry. A document without the field reads as `None`
    /// rather than a made-up `0.0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_degree_actual: Option<f64>,
    /// Number of connected components reachable through the canonical edges
    /// (`0` for a graph with no node).
    ///
    /// Always written by this crate. A document without the field reads as
    /// `None` rather than a made-up `0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_components: Option<usize>,
    /// Global transitivity: `3·triangles / open_triplets`.
    ///
    /// Named for the statistic it is. `None` above the 20 000-node threshold,
    /// where triangle counting would dominate the generation time, and `None`
    /// for a graph with no open triplet to close — `metrics_skipped` says which.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transitivity_global: Option<f64>,
    /// Mean local clustering: the average over nodes of each node's own
    /// coefficient.
    ///
    /// A different statistic from [`Self::transitivity_global`], which weights
    /// by degree. Always `None` here — this producer does not compute it, and
    /// `metrics_skipped` says so rather than leaving a bare null to be read as
    /// zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clustering_mean_local: Option<f64>,
    /// Why any metric above is `None`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metrics_skipped: Vec<SkippedMetric>,
    /// Graph density: `2 · n_edges / (n_nodes · (n_nodes - 1))`.
    ///
    /// `None`, and not serialised, below two nodes, where no pair of nodes can
    /// be an edge, with a `metrics_skipped` entry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub density: Option<f64>,
    /// Degree assortativity (Newman's r). `None` for edgeless graphs where the
    /// quantity is mathematically undefined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assortativity: Option<f64>,
    /// Optional identifier naming the node feature column ordering.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feature_schema: Option<String>,
    /// Producer metadata beyond the fields above (a generator's parameters, for
    /// instance), written after them in sorted key order and read back as is.
    ///
    /// Holds no key of [`RESERVED_METADATA_KEYS`]; a key that names a field
    /// above would be written twice.
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

/// Node entry in the JSON output.
#[derive(Serialize, Deserialize, Clone)]
pub struct NodeJson {
    /// Node index — globally unique within the graph; `0..n_nodes`.
    pub id: usize,
    /// Community / block assignment used as the node's classification label.
    ///
    /// Always `Some(_)` in `v1` documents; `None` (omitted) on unlabelled `v2`
    /// graphs so unlabelled round-trips never invent community `0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub community: Option<usize>,
    /// Optional feature vector. Present for cSBM, absent for plain SBM / BA.
    ///
    /// Read and written as `f64`, so features round-trip without loss.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features: Option<Vec<f64>>,
}

/// Edge (or directed arc, in `v2`) in the JSON output.
#[derive(Serialize, Deserialize, Clone)]
pub struct EdgeJson {
    /// Source endpoint (`source < target` for undirected graphs).
    pub source: usize,
    /// Target endpoint.
    pub target: usize,
    /// Optional strictly positive finite edge weight (`v2` weighted graphs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
}

/// Root structure of the JSON output format.
///
/// Matches the canonical graph-JSON contract:
/// `{ metadata, nodes: [{ id, community, features? }], edges: [{ source, target }] }`
#[derive(Serialize, Deserialize, Clone)]
pub struct GraphOutput {
    /// Aggregate metrics for the whole graph.
    pub metadata: Metadata,
    /// Per-node entries; index in this slice equals `id` for SBM outputs.
    pub nodes: Vec<NodeJson>,
    /// Canonical undirected edge list (`source < target`).
    pub edges: Vec<EdgeJson>,
}

// Core result types (shared by PyG and JSON output paths)

/// Output of SBM / DC-SBM generation. Pure-Rust analogue of [`GraphOutput`] used
/// by callers that want to skip JSON (e.g. `PyG` conversion).
#[derive(Debug)]
pub struct SbmCoreResult {
    /// Canonical undirected edges — invariant `src < dst`.
    pub canonical_edges: Vec<(i64, i64)>,
    /// Community labels indexed by node id.
    pub labels: Vec<usize>,
    /// Effective homophily (see [`Metadata::homophily`]); `None` when the graph
    /// has no edge.
    pub effective_h: Option<f64>,
    /// Number of nodes in the result; mirrors `labels.len()`.
    pub n_nodes: usize,
}

/// Output of cSBM generation — SBM result plus per-node feature vectors.
#[derive(Debug)]
pub struct CsbmCoreResult {
    /// Canonical undirected edges — invariant `src < dst`.
    pub canonical_edges: Vec<(i64, i64)>,
    /// Community labels indexed by node id.
    pub labels: Vec<usize>,
    /// Row-major node features: `x_flat[node_idx · feat_dim .. (node_idx + 1) · feat_dim]`
    /// is the feature vector for `node_idx`. Flat layout avoids one `Vec<Vec<f32>>`
    /// allocation per node and matches `PyG`'s `x` tensor layout.
    pub x_flat: Vec<f32>,
    /// Effective homophily (see [`Metadata::homophily`]); `None` when the graph
    /// has no edge.
    pub effective_h: Option<f64>,
    /// Number of nodes; mirrors `labels.len()`.
    pub n_nodes: usize,
    /// Feature dimension; `x_flat.len() == n_nodes · feat_dim`.
    pub feat_dim: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserved_keys_name_every_metadata_field() -> Result<(), Box<dyn std::error::Error>> {
        // The literal lists every field, so a new one must be added here too.
        let metadata = Metadata {
            schema: GRAPH_SCHEMA_V2_ID.to_owned(),
            plekton_version: Some(PLEKTON_VERSION.to_owned()),
            n_nodes: 1,
            n_edges: 0,
            directed: Some(false),
            weighted: Some(false),
            seed: Some(1),
            homophily: Some(1.0),
            avg_degree_actual: Some(0.0),
            n_components: Some(1),
            transitivity_global: Some(0.0),
            clustering_mean_local: Some(0.0),
            metrics_skipped: vec![SkippedMetric::new("density", "a reason")],
            density: Some(0.0),
            assortativity: Some(0.0),
            feature_schema: Some("columns".to_owned()),
            extra: BTreeMap::new(),
        };
        let value = serde_json::to_value(&metadata)?;
        let written = value.as_object().ok_or("metadata is an object")?;
        // Every named field, and only `clustering_coeff` besides.
        assert_eq!(written.len(), RESERVED_METADATA_KEYS.len() - 1);
        for key in written.keys() {
            assert!(RESERVED_METADATA_KEYS.contains(&key.as_str()), "{key}");
        }
        Ok(())
    }
}
