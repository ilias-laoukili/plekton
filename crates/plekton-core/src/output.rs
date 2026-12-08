// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Graph metrics and core-result → [`GraphOutput`] conversion.

use plekton_metrics::{
    assortativity::degree_assortativity,
    components::count_components,
    density::density as graph_density,
    skipped::SkippedMetric,
    transitivity::{transitivity, TRANSITIVITY_THRESHOLD},
};

use crate::{
    sampling::edge_homophily,
    types::{CsbmCoreResult, EdgeJson, GraphOutput, Metadata, NodeJson, SbmCoreResult},
    SynthGraphError,
};

/// Why `homophily` is `null` for a graph without edges.
const NO_EDGES: &str = "the graph has no edges";

/// Why `homophily` is `null` for a `v1` graph written without labels.
const NO_LABELS: &str = "the graph carries no labels; every node is written in community 0";

/// Why `homophily` is `null` for a `v2` graph written without labels.
const NO_LABELS_V2: &str = "the graph carries no labels";

/// Why undirected-only summary metrics are `null` on a directed `v2` graph.
const DIRECTED_UNSUPPORTED: &str = "this metric is defined here for undirected graphs only";

// Helpers: core result → GraphOutput

/// Convert internally generated `(i64, i64)` edges into validated `usize` pairs,
/// dropping any out-of-range or negative entries without sentinel fallback.
fn edges_to_usize(canonical_edges: &[(i64, i64)], n_nodes: usize) -> Vec<(usize, usize)> {
    canonical_edges
        .iter()
        .filter_map(|&(src, dst)| {
            let u = usize::try_from(src).ok()?;
            let v = usize::try_from(dst).ok()?;
            (u < n_nodes && v < n_nodes).then_some((u, v))
        })
        .collect()
}

/// Computes graph metrics from the canonical edge list by delegating to
/// `plekton-metrics`.
///
/// Returns `(avg_degree_actual, n_components, transitivity_global, density, assortativity)`.
/// Metrics that are mathematically undefined or exceed the node threshold return
/// `None` (paired with a [`SkippedMetric`] entry in [`assemble_graph_output`]).
fn compute_metrics(
    n_nodes: usize,
    edges_usize: &[(usize, usize)],
) -> (Option<f64>, usize, Option<f64>, Option<f64>, Option<f64>) {
    if n_nodes == 0 {
        // No node: no mean degree and no density to speak of, and no component.
        return (None, 0, None, None, None);
    }

    let n_edges = edges_usize.len();
    let avg_degree =
        2.0 * plekton_metrics::count_to_f64(n_edges) / plekton_metrics::count_to_f64(n_nodes);

    let n_components = count_components(n_nodes, edges_usize);
    let transitivity_global = transitivity(n_nodes, edges_usize);
    let density = graph_density(n_nodes, n_edges);
    let assortativity = degree_assortativity(n_nodes, edges_usize);

    (
        Some(avg_degree),
        n_components,
        transitivity_global,
        density,
        assortativity,
    )
}

/// Assemble a [`GraphOutput`] from the parts all result converters share: the
/// metadata block (incl. the `compute_metrics` pass) and the edge list.
///
/// `homophily` is the measured value, or the reason there is none.
fn assemble_graph_output(
    n_nodes: usize,
    edges_usize: &[(usize, usize)],
    homophily: Result<f64, &'static str>,
    nodes: Vec<NodeJson>,
) -> GraphOutput {
    let (avg_degree_actual, n_components, transitivity_global, density, assortativity) =
        compute_metrics(n_nodes, edges_usize);

    // In field order, so the reasons come in the order of the nulls they explain.
    let mut metrics_skipped = Vec::new();
    let homophily = match homophily {
        Ok(value) => Some(value),
        Err(reason) => {
            metrics_skipped.push(SkippedMetric::undefined("homophily", reason));
            None
        }
    };
    if avg_degree_actual.is_none() {
        metrics_skipped.push(SkippedMetric::undefined(
            "avg_degree_actual",
            "the graph has no nodes, so there is no mean to take",
        ));
    }
    if transitivity_global.is_none() {
        metrics_skipped.push(if n_nodes > TRANSITIVITY_THRESHOLD {
            SkippedMetric::too_large("transitivity_global", n_nodes, TRANSITIVITY_THRESHOLD)
        } else {
            SkippedMetric::undefined(
                "transitivity_global",
                "no node has two neighbours, so there is no open triplet to be a fraction of",
            )
        });
    }
    // Named rather than left as a bare null: this generator computes global
    // transitivity and nothing else. Before the two statistics had separate
    // fields, a reader of `clustering_coeff` could not tell which one it held.
    metrics_skipped.push(SkippedMetric::new(
        "clustering_mean_local",
        "this producer computes global transitivity only; mean local clustering is a \
         different statistic and was never measured here",
    ));
    if density.is_none() {
        metrics_skipped.push(SkippedMetric::undefined(
            "density",
            "the graph has fewer than two nodes, so no pair of them can be an edge",
        ));
    }
    if assortativity.is_none() {
        metrics_skipped.push(SkippedMetric::undefined(
            "assortativity",
            "the graph has no edges, or every edge joins the same degree pair",
        ));
    }

    GraphOutput {
        metadata: Metadata {
            schema: crate::types::GRAPH_SCHEMA_ID.to_string(),
            plekton_version: None,
            n_nodes,
            n_edges: edges_usize.len(),
            directed: None,
            weighted: None,
            seed: None,
            homophily,
            avg_degree_actual,
            n_components: Some(n_components),
            // Deprecated, and written with exactly the value it has always held
            // here so no reader breaks in this cycle.
            clustering_coeff: transitivity_global,
            transitivity_global,
            clustering_mean_local: None,
            metrics_skipped,
            density,
            assortativity,
            feature_schema: None,
        },
        nodes,
        edges: edges_usize
            .iter()
            .map(|&(source, target)| EdgeJson {
                source,
                target,
                weight: None,
            })
            .collect(),
    }
}

/// Assemble a `plekton.graph/v2` [`GraphOutput`], stamping `plekton_version`,
/// `directed`, `weighted`, and optional `seed`.
fn assemble_graph_output_v2(
    n_nodes: usize,
    edges_usize: &[(usize, usize)],
    weights: Option<&[f64]>,
    directed: bool,
    seed: Option<u64>,
    homophily: Result<f64, &'static str>,
    nodes: Vec<NodeJson>,
) -> GraphOutput {
    let (avg_degree_actual, n_components, transitivity_global, density, assortativity) = if directed
    {
        if n_nodes == 0 {
            (None, 0, None, None, None)
        } else {
            let n_edges = edges_usize.len();
            let avg_deg =
                plekton_metrics::count_to_f64(n_edges) / plekton_metrics::count_to_f64(n_nodes);
            let comps = count_components(n_nodes, edges_usize);
            let dens = if n_nodes >= 2 {
                let n = plekton_metrics::count_to_f64(n_nodes);
                Some(plekton_metrics::count_to_f64(n_edges) / (n * (n - 1.0)))
            } else {
                None
            };
            (Some(avg_deg), comps, None, dens, None)
        }
    } else {
        compute_metrics(n_nodes, edges_usize)
    };

    let mut metrics_skipped = Vec::new();
    let homophily = match homophily {
        Ok(value) => Some(value),
        Err(reason) => {
            metrics_skipped.push(SkippedMetric::undefined("homophily", reason));
            None
        }
    };
    if avg_degree_actual.is_none() {
        metrics_skipped.push(SkippedMetric::undefined(
            "avg_degree_actual",
            "the graph has no nodes, so there is no mean to take",
        ));
    }
    if transitivity_global.is_none() {
        metrics_skipped.push(if directed {
            SkippedMetric::undefined("transitivity_global", DIRECTED_UNSUPPORTED)
        } else if n_nodes > TRANSITIVITY_THRESHOLD {
            SkippedMetric::too_large("transitivity_global", n_nodes, TRANSITIVITY_THRESHOLD)
        } else {
            SkippedMetric::undefined(
                "transitivity_global",
                "no node has two neighbours, so there is no open triplet to be a fraction of",
            )
        });
    }
    metrics_skipped.push(SkippedMetric::new(
        "clustering_mean_local",
        "this producer computes global transitivity only; mean local clustering is a \
         different statistic and was never measured here",
    ));
    if density.is_none() {
        metrics_skipped.push(SkippedMetric::undefined(
            "density",
            "the graph has fewer than two nodes, so no pair of them can be an edge",
        ));
    }
    if assortativity.is_none() {
        metrics_skipped.push(SkippedMetric::undefined(
            "assortativity",
            if directed {
                DIRECTED_UNSUPPORTED
            } else {
                "the graph has no edges, or every edge joins the same degree pair"
            },
        ));
    }

    let edges = edges_usize
        .iter()
        .enumerate()
        .map(|(idx, &(source, target))| EdgeJson {
            source,
            target,
            weight: weights.map(|w| w[idx]),
        })
        .collect();

    GraphOutput {
        metadata: Metadata {
            schema: crate::types::GRAPH_SCHEMA_V2_ID.to_string(),
            plekton_version: Some(crate::types::PLEKTON_VERSION.to_string()),
            n_nodes,
            n_edges: edges_usize.len(),
            directed: Some(directed),
            weighted: Some(weights.is_some()),
            seed,
            homophily,
            avg_degree_actual,
            n_components: Some(n_components),
            // v1 only: v2 readers take transitivity_global.
            clustering_coeff: None,
            transitivity_global,
            clustering_mean_local: None,
            metrics_skipped,
            density,
            assortativity,
            feature_schema: None,
        },
        nodes,
        edges,
    }
}

/// Converts raw canonical undirected edges, optional per-node community labels,
/// and optional row-major node features into a canonical [`GraphOutput`].
///
/// Works uniformly for SBM, DC-SBM, fitted SBM, cSBM, and BA graphs. Without
/// labels (`None`), every node is written in community `0`, since the field is
/// required, and `homophily` is `null` with the reason in `metrics_skipped`:
/// there is no labelling to measure.
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] if `labels` does not hold
/// `n_nodes` entries or an edge endpoint is negative or out of bounds
/// (`>= n_nodes`), or [`SynthGraphError::Feature`] if `x_flat` does not have
/// length `n_nodes * feat_dim`.
pub fn arrays_to_graph_output(
    n_nodes: usize,
    canonical_edges: &[(i64, i64)],
    labels: Option<&[usize]>,
    x_flat: Option<(&[f32], usize)>,
) -> Result<GraphOutput, SynthGraphError> {
    if let Some(labels) = labels.filter(|labels| labels.len() != n_nodes) {
        return Err(SynthGraphError::InvalidParameter(format!(
            "labels has {} entries for n_nodes={n_nodes}",
            labels.len()
        )));
    }
    let mut edges_usize = Vec::with_capacity(canonical_edges.len());
    let mut seen_edges = std::collections::HashSet::with_capacity(canonical_edges.len());
    for &(src, dst) in canonical_edges {
        let Ok(u) = usize::try_from(src) else {
            return Err(SynthGraphError::InvalidParameter(format!(
                "edge endpoint {src} must be non-negative"
            )));
        };
        let Ok(v) = usize::try_from(dst) else {
            return Err(SynthGraphError::InvalidParameter(format!(
                "edge endpoint {dst} must be non-negative"
            )));
        };
        if u >= n_nodes || v >= n_nodes {
            return Err(SynthGraphError::InvalidParameter(format!(
                "edge ({u}, {v}) out of bounds for n_nodes={n_nodes}"
            )));
        }
        if u >= v {
            return Err(SynthGraphError::InvalidParameter(format!(
                "edge ({u}, {v}) is not canonical (expected u < v without self-loops)"
            )));
        }
        if !seen_edges.insert((u, v)) {
            return Err(SynthGraphError::InvalidParameter(format!(
                "duplicate canonical edge ({u}, {v})"
            )));
        }
        edges_usize.push((u, v));
    }

    let community = |node_idx: usize| Some(labels.map_or(0, |labels| labels[node_idx]));
    let nodes = match x_flat {
        Some((flat, feat_dim)) => {
            let expected = n_nodes.checked_mul(feat_dim).ok_or_else(|| {
                SynthGraphError::Feature(format!(
                    "n_nodes ({n_nodes}) * feat_dim ({feat_dim}) overflows usize"
                ))
            })?;
            if flat.len() != expected {
                return Err(SynthGraphError::Feature(format!(
                    "feature buffer length {} does not match n_nodes ({n_nodes}) * feat_dim ({feat_dim})",
                    flat.len()
                )));
            }
            if flat.iter().any(|v| !v.is_finite()) {
                return Err(SynthGraphError::Feature(
                    "x must contain only finite values".into(),
                ));
            }
            (0..n_nodes)
                .map(|node_idx| NodeJson {
                    id: node_idx,
                    community: community(node_idx),
                    features: Some(flat[node_idx * feat_dim..(node_idx + 1) * feat_dim].to_vec()),
                })
                .collect()
        }
        None => (0..n_nodes)
            .map(|node_idx| NodeJson {
                id: node_idx,
                community: community(node_idx),
                features: None,
            })
            .collect(),
    };

    let homophily = match labels {
        Some(labels) => edge_homophily(canonical_edges, labels)?.ok_or(NO_EDGES),
        None => Err(NO_LABELS),
    };
    Ok(assemble_graph_output(
        n_nodes,
        &edges_usize,
        homophily,
        nodes,
    ))
}

fn build_nodes_json(
    n_nodes: usize,
    x_flat: Option<(&[f32], usize)>,
    mut community_for: impl FnMut(usize) -> Option<usize>,
) -> Result<Vec<NodeJson>, SynthGraphError> {
    match x_flat {
        Some((flat, feat_dim)) => {
            let expected = n_nodes.checked_mul(feat_dim).ok_or_else(|| {
                SynthGraphError::Feature(format!(
                    "n_nodes ({n_nodes}) * feat_dim ({feat_dim}) overflows usize"
                ))
            })?;
            if flat.len() != expected {
                return Err(SynthGraphError::Feature(format!(
                    "feature buffer length {} does not match n_nodes ({n_nodes}) * feat_dim ({feat_dim})",
                    flat.len()
                )));
            }
            if flat.iter().any(|v| !v.is_finite()) {
                return Err(SynthGraphError::Feature(
                    "x must contain only finite values".into(),
                ));
            }
            Ok((0..n_nodes)
                .map(|node_idx| NodeJson {
                    id: node_idx,
                    community: community_for(node_idx),
                    features: Some(flat[node_idx * feat_dim..(node_idx + 1) * feat_dim].to_vec()),
                })
                .collect())
        }
        None => Ok((0..n_nodes)
            .map(|node_idx| NodeJson {
                id: node_idx,
                community: community_for(node_idx),
                features: None,
            })
            .collect()),
    }
}

fn validate_simple_edges(
    n_nodes: usize,
    edges: &[(i64, i64)],
    directed: bool,
) -> Result<Vec<(usize, usize)>, SynthGraphError> {
    let mut edges_usize = Vec::with_capacity(edges.len());
    let mut seen_edges = std::collections::HashSet::with_capacity(edges.len());
    for &(src, dst) in edges {
        let Ok(u) = usize::try_from(src) else {
            return Err(SynthGraphError::InvalidParameter(format!(
                "edge endpoint {src} must be non-negative"
            )));
        };
        let Ok(v) = usize::try_from(dst) else {
            return Err(SynthGraphError::InvalidParameter(format!(
                "edge endpoint {dst} must be non-negative"
            )));
        };
        if u >= n_nodes || v >= n_nodes {
            return Err(SynthGraphError::InvalidParameter(format!(
                "edge ({u}, {v}) out of bounds for n_nodes={n_nodes}"
            )));
        }
        if u == v {
            return Err(SynthGraphError::InvalidParameter(format!(
                "edge ({u}, {v}) is a self-loop"
            )));
        }
        if !directed && u > v {
            return Err(SynthGraphError::InvalidParameter(format!(
                "undirected edge ({u}, {v}) is not canonical (expected u < v)"
            )));
        }
        if !seen_edges.insert((u, v)) {
            return Err(SynthGraphError::InvalidParameter(format!(
                "duplicate edge ({u}, {v})"
            )));
        }
        edges_usize.push((u, v));
    }
    Ok(edges_usize)
}

/// Validates and converts raw edges, optional node labels, optional node
/// features, optional positive edge weights, and orientation into a
/// `plekton.graph/v2` [`GraphOutput`].
///
/// Unlike the `v1` writer ([`arrays_to_graph_output`]), unlabelled graphs omit
/// `community` on every node instead of writing `0`, directed arcs are
/// preserved, positive finite weights are written per edge, and
/// `metadata.plekton_version` records the producer crate version.
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] for bad labels, out-of-range
/// or non-simple edges, or non-finite/non-positive/mismatched weights, or
/// [`SynthGraphError::Feature`] for invalid node features.
pub fn arrays_to_graph_output_v2(
    n_nodes: usize,
    edges: &[(i64, i64)],
    labels: Option<&[usize]>,
    x_flat: Option<(&[f32], usize)>,
    weights: Option<&[f64]>,
    directed: bool,
    seed: Option<u64>,
) -> Result<GraphOutput, SynthGraphError> {
    if let Some(labels) = labels.filter(|labels| labels.len() != n_nodes) {
        return Err(SynthGraphError::InvalidParameter(format!(
            "labels has {} entries for n_nodes={n_nodes}",
            labels.len()
        )));
    }
    if let Some(w) = weights {
        if w.len() != edges.len() {
            return Err(SynthGraphError::InvalidParameter(format!(
                "weights has {} entries for {} edges",
                w.len(),
                edges.len()
            )));
        }
        if let Some((idx, &bad)) = w
            .iter()
            .enumerate()
            .find(|(_, val)| !val.is_finite() || **val <= 0.0)
        {
            return Err(SynthGraphError::InvalidParameter(format!(
                "weight at edge {idx} must be finite and > 0, got {bad}"
            )));
        }
    }
    let edges_usize = validate_simple_edges(n_nodes, edges, directed)?;
    let nodes = build_nodes_json(n_nodes, x_flat, |idx| labels.map(|lbls| lbls[idx]))?;
    let homophily = match labels {
        Some(labels) => edge_homophily(edges, labels)?.ok_or(NO_EDGES),
        None => Err(NO_LABELS_V2),
    };
    Ok(assemble_graph_output_v2(
        n_nodes,
        &edges_usize,
        weights,
        directed,
        seed,
        homophily,
        nodes,
    ))
}

/// Converts an SBM result into the `v1` JSON output structure.
#[must_use]
pub fn sbm_result_to_graph_output(result: &SbmCoreResult) -> GraphOutput {
    let nodes = (0..result.n_nodes)
        .map(|node_idx| NodeJson {
            id: node_idx,
            community: Some(result.labels[node_idx]),
            features: None,
        })
        .collect();
    let edges_usize = edges_to_usize(&result.canonical_edges, result.n_nodes);
    assemble_graph_output(
        result.n_nodes,
        &edges_usize,
        result.effective_h.ok_or(NO_EDGES),
        nodes,
    )
}

/// Converts an SBM result into the `v2` JSON output structure.
#[must_use]
pub fn sbm_result_to_graph_output_v2(result: &SbmCoreResult, seed: Option<u64>) -> GraphOutput {
    let nodes = (0..result.n_nodes)
        .map(|node_idx| NodeJson {
            id: node_idx,
            community: Some(result.labels[node_idx]),
            features: None,
        })
        .collect();
    let edges_usize = edges_to_usize(&result.canonical_edges, result.n_nodes);
    assemble_graph_output_v2(
        result.n_nodes,
        &edges_usize,
        None,
        false,
        seed,
        result.effective_h.ok_or(NO_EDGES),
        nodes,
    )
}

/// Converts a cSBM result into the `v1` JSON output structure.
#[must_use]
pub fn csbm_result_to_graph_output(result: &CsbmCoreResult) -> GraphOutput {
    let nodes = (0..result.n_nodes)
        .map(|node_idx| {
            let feats: Vec<f32> = result.x_flat
                [node_idx * result.feat_dim..(node_idx + 1) * result.feat_dim]
                .to_vec();
            NodeJson {
                id: node_idx,
                community: Some(result.labels[node_idx]),
                features: Some(feats),
            }
        })
        .collect();
    let edges_usize = edges_to_usize(&result.canonical_edges, result.n_nodes);
    assemble_graph_output(
        result.n_nodes,
        &edges_usize,
        result.effective_h.ok_or(NO_EDGES),
        nodes,
    )
}

/// Converts a cSBM result into the `v2` JSON output structure.
#[must_use]
pub fn csbm_result_to_graph_output_v2(result: &CsbmCoreResult, seed: Option<u64>) -> GraphOutput {
    let nodes = (0..result.n_nodes)
        .map(|node_idx| {
            let feats: Vec<f32> = result.x_flat
                [node_idx * result.feat_dim..(node_idx + 1) * result.feat_dim]
                .to_vec();
            NodeJson {
                id: node_idx,
                community: Some(result.labels[node_idx]),
                features: Some(feats),
            }
        })
        .collect();
    let edges_usize = edges_to_usize(&result.canonical_edges, result.n_nodes);
    assemble_graph_output_v2(
        result.n_nodes,
        &edges_usize,
        None,
        false,
        seed,
        result.effective_h.ok_or(NO_EDGES),
        nodes,
    )
}

/// Collects optional node labels from [`NodeJson`] entries.
///
/// Returns `Ok(Some(labels))` when every node carries a `community`, `Ok(None)`
/// when no node does (or when `nodes` is empty), and an error when labels are
/// only partially supplied.
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] if some (but not all) nodes
/// carry a `community` field.
pub fn collect_node_labels(nodes: &[NodeJson]) -> Result<Option<Vec<usize>>, SynthGraphError> {
    let any_present = nodes.iter().any(|n| n.community.is_some());
    if !any_present {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(nodes.len());
    for node in nodes {
        let Some(c) = node.community else {
            return Err(SynthGraphError::InvalidParameter(format!(
                "node {} is missing community — all nodes must have a community label or none",
                node.id
            )));
        };
        out.push(c);
    }
    Ok(Some(out))
}

/// Collects optional positive finite edge weights from [`EdgeJson`] entries.
///
/// Validates consistency with `weighted_hint` (`metadata.weighted` in `v2`).
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] if weights are partial,
/// contradict `weighted_hint`, or contain non-finite or non-positive values.
pub fn collect_edge_weights(
    edges: &[EdgeJson],
    weighted_hint: Option<bool>,
) -> Result<Option<Vec<f64>>, SynthGraphError> {
    let any_present = edges.iter().any(|e| e.weight.is_some());
    if weighted_hint == Some(false) && any_present {
        return Err(SynthGraphError::InvalidParameter(
            "metadata.weighted is false, but an edge carries a weight".into(),
        ));
    }
    if edges.is_empty() {
        return Ok((weighted_hint == Some(true)).then(Vec::new));
    }
    if !any_present {
        if weighted_hint == Some(true) {
            return Err(SynthGraphError::InvalidParameter(
                "metadata.weighted is true, but edges carry no weight".into(),
            ));
        }
        return Ok(None);
    }
    let mut out = Vec::with_capacity(edges.len());
    for (idx, edge) in edges.iter().enumerate() {
        let Some(w) = edge.weight else {
            return Err(SynthGraphError::InvalidParameter(format!(
                "edge {idx} ({}, {}) is missing weight — all edges must carry a weight or none",
                edge.source, edge.target
            )));
        };
        if !w.is_finite() || w <= 0.0 {
            return Err(SynthGraphError::InvalidParameter(format!(
                "edge {idx} ({}, {}) weight must be finite and > 0, got {w}",
                edge.source, edge.target
            )));
        }
        out.push(w);
    }
    Ok(Some(out))
}

/// Collects node features into a flat buffer.
/// Returns `Some((feat_dim, flat))` if all nodes have features, `None` if none do,
/// or an error if the feature vectors are inconsistent.
///
/// # Errors
/// Returns [`SynthGraphError`] if some (but not all) nodes carry features, or if
/// the per-node feature vectors differ in length.
pub fn collect_node_features(
    nodes: &[NodeJson],
) -> Result<Option<(usize, Vec<f32>)>, SynthGraphError> {
    // Validate every node before allocating the flat buffer so malformed input
    // cannot force an out-of-memory reservation from one oversized node.
    let Some(feat_dim) = nodes
        .iter()
        .find_map(|node| node.features.as_ref().map(Vec::len))
    else {
        return Ok(None);
    };
    for node in nodes {
        match &node.features {
            Some(feats) if feats.len() == feat_dim => {}
            Some(feats) => {
                return Err(SynthGraphError::Feature(format!(
                    "node {} has {} features, expected {feat_dim}",
                    node.id,
                    feats.len()
                )));
            }
            None => {
                return Err(SynthGraphError::Feature(format!(
                    "node {} is missing features — all nodes must have features or none",
                    node.id
                )));
            }
        }
    }
    let total = nodes.len().checked_mul(feat_dim).ok_or_else(|| {
        SynthGraphError::Feature(format!(
            "n_nodes ({}) * feat_dim ({feat_dim}) overflows usize",
            nodes.len()
        ))
    })?;
    let mut flat: Vec<f32> = Vec::with_capacity(total);
    for node in nodes {
        if let Some(feats) = &node.features {
            flat.extend_from_slice(feats);
        }
    }
    Ok(Some((feat_dim, flat)))
}

#[cfg(test)]
// exact-value assertions on deterministic metric outputs
mod tests {
    use super::*;

    #[test]
    fn compute_metrics_empty_graph() {
        let (avg, comps, clust, density, assort) = compute_metrics(5, &[]);
        // 0 edges over 5 nodes: a real mean degree of 0.
        assert_eq!(avg.map(f64::to_bits), Some(0.0_f64.to_bits()));
        assert_eq!(comps, 5); // all isolated
                              // no edges → no open triplets → transitivity undefined
        assert_eq!(clust, None);
        // density of a graph with 5 nodes and 0 edges = 0.0
        assert_eq!(density, Some(0.0));
        // no edges → assortativity undefined
        assert_eq!(assort, None);
    }

    #[test]
    fn compute_metrics_zero_nodes() {
        // No node: no mean degree and no density, rather than a made-up 0.0.
        let (avg, comps, clust, density, assort) = compute_metrics(0, &[]);
        assert_eq!(avg, None);
        assert_eq!(comps, 0);
        assert_eq!(clust, None);
        assert_eq!(density, None);
        assert_eq!(assort, None);
    }

    #[test]
    fn compute_metrics_single_node_has_no_density() {
        let (avg, comps, _, density, _) = compute_metrics(1, &[]);
        assert_eq!(avg.map(f64::to_bits), Some(0.0_f64.to_bits()));
        assert_eq!(comps, 1);
        assert_eq!(density, None);
    }

    /// The `metrics_skipped` entry for `metric`, if any.
    fn skipped_reason<'a>(graph: &'a GraphOutput, metric: &str) -> Option<&'a str> {
        graph
            .metadata
            .metrics_skipped
            .iter()
            .find(|skipped| skipped.metric == metric)
            .map(|skipped| skipped.reason.as_str())
    }

    #[test]
    fn every_undefined_metric_is_null_with_a_reason() -> Result<(), Box<dyn std::error::Error>> {
        // No node: no homophily, mean degree or density, each with its reason.
        let empty = arrays_to_graph_output(0, &[], Some(&[]), None)?;
        assert_eq!(empty.metadata.homophily, None);
        assert_eq!(empty.metadata.avg_degree_actual, None);
        assert_eq!(empty.metadata.n_components, Some(0));
        assert_eq!(empty.metadata.density, None);
        assert_eq!(
            skipped_reason(&empty, "homophily"),
            Some("undefined here: the graph has no edges")
        );
        assert!(skipped_reason(&empty, "avg_degree_actual").is_some());
        assert!(skipped_reason(&empty, "density").is_some());

        // One node: a mean degree of 0, but no density.
        let single = arrays_to_graph_output(1, &[], Some(&[0]), None)?;
        assert_eq!(
            single.metadata.avg_degree_actual.map(f64::to_bits),
            Some(0.0_f64.to_bits())
        );
        assert_eq!(single.metadata.density, None);
        assert!(skipped_reason(&single, "avg_degree_actual").is_none());
        assert!(skipped_reason(&single, "density").is_some());

        // No labels: every node in community 0, and no homophily to report.
        let unlabelled = arrays_to_graph_output(3, &[(0, 1), (1, 2)], None, None)?;
        assert!(unlabelled
            .nodes
            .iter()
            .all(|node| node.community == Some(0)));
        assert_eq!(unlabelled.metadata.homophily, None);
        assert_eq!(
            skipped_reason(&unlabelled, "homophily"),
            Some(
                "undefined here: the graph carries no labels; every node is written in \
                 community 0"
            )
        );

        // One community is a labelling: every edge stays inside it.
        let one_community = arrays_to_graph_output(3, &[(0, 1), (1, 2)], Some(&[0, 0, 0]), None)?;
        assert_eq!(
            one_community.metadata.homophily.map(f64::to_bits),
            Some(1.0_f64.to_bits())
        );
        assert!(skipped_reason(&one_community, "homophily").is_none());
        Ok(())
    }

    #[test]
    fn labels_must_cover_every_node() {
        let err = arrays_to_graph_output(3, &[(0, 1)], Some(&[0, 0]), None);
        assert!(matches!(err, Err(SynthGraphError::InvalidParameter(_))));
    }

    #[test]
    fn compute_metrics_triangle() -> Result<(), Box<dyn std::error::Error>> {
        // 3 nodes forming a triangle: (0,1), (1,2), (0,2)
        let edges = vec![(0, 1), (1, 2), (0, 2)];
        let (avg, comps, clust, density, assort) = compute_metrics(3, &edges);
        let avg = avg.ok_or("expected a mean degree")?;
        assert!((avg - 2.0).abs() < 1e-9, "avg_degree={avg}");
        assert_eq!(comps, 1);
        assert!(
            (clust.ok_or("expected a value")? - 1.0).abs() < 1e-9,
            "clustering={clust:?}"
        );
        // K3 is a complete graph: density = 1.0
        assert!(
            (density.ok_or("expected a value")? - 1.0).abs() < 1e-9,
            "density={density:?}"
        );
        // K3: all nodes degree 2 → zero degree variance → assortativity undefined
        assert_eq!(assort, None);
        Ok(())
    }

    #[test]
    fn compute_metrics_two_components() {
        // 4 nodes: (0,1) and (2,3) — two separate edges
        let edges = vec![(0, 1), (2, 3)];
        let (_, comps, _, _, _) = compute_metrics(4, &edges);
        assert_eq!(comps, 2);
    }

    #[test]
    fn compute_metrics_large_no_clustering() {
        // n_nodes > 20_000 → clustering_coeff must be None
        let (_, _, clust, _, _) = compute_metrics(20_001, &[]);
        assert!(clust.is_none());
    }

    #[test]
    fn compute_metrics_path_graph() -> Result<(), Box<dyn std::error::Error>> {
        // Path 0-1-2: no triangles → clustering = 0
        let edges = vec![(0, 1), (1, 2)];
        let (avg, comps, clust, density, _assort) = compute_metrics(3, &edges);
        let avg = avg.ok_or("expected a mean degree")?;
        assert!((avg - 4.0 / 3.0).abs() < 1e-9, "avg_degree={avg}");
        assert_eq!(comps, 1);
        assert_eq!(clust, Some(0.0));
        // density: 2 edges / (3*2/2=3 max) = 2/3
        assert!(
            (density.ok_or("expected a value")? - 2.0 / 3.0).abs() < 1e-9,
            "density={density:?}"
        );
        Ok(())
    }

    #[test]
    fn compute_metrics_star_is_disassortative() -> Result<(), Box<dyn std::error::Error>> {
        // Star K_{1,3}: hub (node 0) degree=3, leaves degree=1 → r < 0
        let edges = vec![(0, 1), (0, 2), (0, 3)];
        let (_, _, _, _, assort) = compute_metrics(4, &edges);
        assert!(
            assort.ok_or("expected a value")? < 0.0,
            "star should be disassortative, got {assort:?}"
        );
        Ok(())
    }

    #[test]
    fn compute_metrics_density_complete_k4() -> Result<(), Box<dyn std::error::Error>> {
        // K4: 6 edges, N=4 → density = 6 / (4*3/2) = 1.0
        let edges = vec![(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        let (_, _, _, density, _) = compute_metrics(4, &edges);
        assert!(
            (density.ok_or("expected a value")? - 1.0).abs() < 1e-9,
            "density={density:?}"
        );
        Ok(())
    }
}
