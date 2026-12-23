// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Graphs whose ties follow a mixing target per node attribute.
//!
//! The SBM generators take one block label and one homophily, or a fitted
//! block matrix. Social layers need more: marriages heterophilous on sex and
//! homophilous on age; friendships homophilous on milieu, age, place and
//! opinion at once; ties only inside a household or a workplace; a cap of one
//! partner. This generator takes:
//!
//! * a category per node for each attribute;
//! * an optional group per node: ties stay inside a group, and a node without
//!   a group takes no tie;
//! * a wanted degree per node (given, or drawn around a mean), with a cap;
//! * per attribute, the share of ties joining two nodes of the same category
//!   (`within`), or the share of ties between every pair of categories
//!   (`matrix`);
//! * optionally, a clustering target (the share of paths of two ties that
//!   close into a triangle: friends of friends who are friends);
//! * optionally, a strength per tie, higher when the two ends are alike;
//! * optionally, ties that go one way (`directed`: who follows whom), with a
//!   heavy tail of popular nodes.
//!
//! Above the random rate (the within share if ties ignored the attribute) a
//! layer is homophilous on that attribute; below it, heterophilous.
//!
//! How (undirected): nodes sharing all their targeted categories form a block.
//! Iterative proportional fitting finds how many tie ends should go between
//! each pair of blocks, so that every block keeps its degrees and every
//! attribute meets its target. Ties are then placed block pair by block pair,
//! inside groups, up to each node's wanted degree; a second pass fills the
//! degrees still wanted, only where the targets allow ties. A clustering
//! target then rewires pairs of ties to close triangles, keeping every degree
//! and the mixing.
//!
//! How (directed): each node follows its wanted number of others, drawn with
//! weight `popularity x factors`, where the popularity of a node is
//! log-normal and the factors, one per attribute and pair of categories, are
//! fitted so that every attribute meets its target.
//!
//! The result reports, for every attribute, the target next to the measured
//! within share, random rate and assortativity, and the target clustering
//! next to the measured transitivity.

use std::collections::{BTreeMap, HashMap, HashSet};

use plekton_kernels::canonical::canon_edge as pair;
use plekton_metrics::{
    count_to_f64 as to_f64, mixing::attribute_mixing, skipped::SkippedMetric,
    transitivity::transitivity,
};
use rand::{distributions::WeightedIndex, seq::SliceRandom, Rng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, LogNormal, Normal};
use serde::{Deserialize, Serialize};

use crate::{
    sampling::{check_size, seeded_rng},
    SynthGraphError,
};

/// Maximum `n_blocks × n_blocks` entries allowed in undirected IPF tables
/// (~128 MB per matrix), matching `plekton-fit`'s quadratic budget.
const MAX_MIXING_BLOCKS_SQ: usize = 16_000_000;

/// Rounds of iterative proportional fitting.
const FIT_ROUNDS: usize = 30;
/// Attempts to place one tie before giving it up.
const PLACE_TRIES: usize = 20;
/// Rewiring attempts per tie when closing triangles.
const REWIRE_TRIES: usize = 200;
/// How far closing triangles may move the mixing of a targeted attribute:
/// the share of ties whose pair of categories changed.
const MIX_SLACK: f64 = 0.02;

/// Category names and the category index of every node, per attribute.
type Codes<'a> = BTreeMap<&'a str, (Vec<String>, Vec<usize>)>;

/// Target mixing of one attribute: exactly one of `within` or `matrix`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MixingTarget {
    /// Share of ties joining two nodes of the same category, in `[0, 1]`.
    /// `0` on sex for marriages: every tie joins a man and a woman.
    #[serde(default)]
    pub within: Option<f64>,
    /// Share of ties between each pair of categories, e.g.
    /// `{"female": {"male": 1.0}}`. Made symmetric and normalised to sum to 1.
    #[serde(default)]
    pub matrix: Option<BTreeMap<String, BTreeMap<String, f64>>>,
}

/// Strength of every tie, in `(0, 1)`: on the logit scale, the logit of
/// `mean`, plus normal noise of σ `spread`, plus `same[a]` when both ends
/// share their category of attribute `a`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StrengthSpec {
    /// Typical strength, in `(0, 1)`.
    pub mean: f64,
    /// σ of the noise on the logit scale; `0` gives every tie `mean`.
    #[serde(default)]
    pub spread: f64,
    /// Added on the logit scale when both ends share the attribute's category.
    #[serde(default)]
    pub same: BTreeMap<String, f64>,
}

/// What to generate. Every per-node list has `nodes` entries.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MixingRequest {
    /// Number of nodes.
    pub nodes: usize,
    /// Seed for reproducible output; `None` draws one from the OS.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Category of every node, per attribute name.
    #[serde(default)]
    pub attributes: BTreeMap<String, Vec<String>>,
    /// Group of every node; ties stay inside groups; `null` takes no tie.
    #[serde(default)]
    pub groups: Option<Vec<Option<String>>>,
    /// Wanted degree of every node. Replaces `mean_degree`.
    #[serde(default)]
    pub degrees: Option<Vec<usize>>,
    /// Mean wanted degree, used when `degrees` is not given.
    #[serde(default)]
    pub mean_degree: Option<f64>,
    /// Spread of wanted degrees around `mean_degree` (σ of a log-normal);
    /// `0` gives everyone the same degree.
    #[serde(default)]
    pub degree_spread: f64,
    /// Cap on every node's degree (`1` for a matching).
    #[serde(default)]
    pub max_degree: Option<usize>,
    /// Target mixing per attribute name.
    #[serde(default)]
    pub mixing: BTreeMap<String, MixingTarget>,
    /// Ties go one way, `(from, to)`: each node follows its wanted degree of
    /// others (out-degree), and is followed according to its popularity.
    #[serde(default)]
    pub directed: bool,
    /// σ of the log-normal popularity of the nodes (directed only); the larger,
    /// the heavier the tail of the most followed.
    #[serde(default)]
    pub popularity_spread: f64,
    /// Target transitivity, in `[0, 1]` (undirected only).
    #[serde(default)]
    pub clustering: Option<f64>,
    /// Strength of every tie.
    #[serde(default)]
    pub strength: Option<StrengthSpec>,
}

/// Measured mixing of one attribute, next to its target.
#[derive(Debug, Clone, Serialize)]
pub struct AttributeReport {
    /// Target within share, if the attribute had a target.
    pub target: Option<f64>,
    /// Measured share of ties inside a category.
    pub within: Option<f64>,
    /// Within share if ties ignored the attribute.
    pub random: Option<f64>,
    /// Newman's assortativity.
    pub r: Option<f64>,
}

/// Clustering: target and measured transitivity.
#[derive(Debug, Clone, Serialize)]
pub struct ClusteringReport {
    /// Target transitivity, if one was given.
    pub target: Option<f64>,
    /// Measured transitivity (`None` for a directed graph, or without a path
    /// of two ties).
    pub transitivity: Option<f64>,
}

/// A generated graph and its report.
#[derive(Debug, Clone, Serialize)]
pub struct MixingGraph {
    /// Ties, sorted: `(a, b)` with `a < b`, or `(from, to)` when directed.
    pub edges: Vec<(usize, usize)>,
    /// Whether ties go one way.
    pub directed: bool,
    /// Strength of every tie, in the order of `edges`, when asked.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strengths: Option<Vec<f64>>,
    /// Mean wanted degree of the nodes that can take ties (out-degree when
    /// directed); `None` when no node can take one — no node at all, or every
    /// wanted degree 0 — so the mean would be over nothing.
    pub wanted_degree: Option<f64>,
    /// Mean degree reached by the same nodes; `None` exactly when
    /// [`Self::wanted_degree`] is.
    pub mean_degree: Option<f64>,
    /// Mixing of every attribute given, targeted or not.
    pub mixing: BTreeMap<String, AttributeReport>,
    /// Clustering, target and measured.
    pub clustering: ClusteringReport,
    /// Why [`Self::wanted_degree`] and [`Self::mean_degree`] are `None`, when
    /// they are.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub metrics_skipped: Vec<SkippedMetric>,
}

/// Generates a graph from a [`MixingRequest`].
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] when a per-node list has the
/// wrong length, a target names an attribute that is not given, a `within`
/// is outside `[0, 1]`, a target has both or neither of `within` and
/// `matrix`, neither `degrees` nor `mean_degree` is given, a clustering
/// target is outside `[0, 1]` or given for a directed graph, or a strength
/// is malformed.
pub fn generate_mixing_graph(request: &MixingRequest) -> Result<MixingGraph, SynthGraphError> {
    check_size("nodes", request.nodes)?;
    validate(request)?;
    let n = request.nodes;
    let mut rng = seeded_rng(request.seed);

    let groups = group_ids(request);
    let wanted = wanted_degrees(request, &groups, &mut rng)?;

    // Category index of every node, per attribute.
    let mut codes: BTreeMap<&str, (Vec<String>, Vec<usize>)> = BTreeMap::new();
    for (name, values) in &request.attributes {
        let mut names: Vec<String> = values.clone();
        names.sort();
        names.dedup();
        let index: HashMap<&str, usize> = names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        let per_node = values
            .iter()
            .map(|v| index.get(v.as_str()).copied().unwrap_or(0))
            .collect();
        codes.insert(name.as_str(), (names, per_node));
    }

    let edges = if request.directed {
        directed_ties(request, &codes, &wanted, &groups, &mut rng)?
    } else {
        let edges = undirected_ties(request, &codes, &wanted, &groups, &mut rng)?;
        match request.clustering {
            Some(target) => {
                let labels: Vec<&[usize]> = request
                    .mixing
                    .keys()
                    .map(|a| codes[a.as_str()].1.as_slice())
                    .collect();
                close_triangles(edges, n, target, &labels, &mut rng)
            }
            None => edges,
        }
    };
    let strengths = match &request.strength {
        Some(spec) => Some(tie_strengths(spec, &edges, &codes, &mut rng)?),
        None => None,
    };

    let reaching: Vec<usize> = (0..n).filter(|&u| wanted[u] > 0).collect();
    let mut degree = vec![0usize; n];
    for &(a, b) in &edges {
        degree[a] += 1;
        if !request.directed {
            degree[b] += 1;
        }
    }
    // A mean over the nodes that can take ties: none when there are none.
    let mean = |xs: &[usize]| {
        (!reaching.is_empty())
            .then(|| to_f64(reaching.iter().map(|&u| xs[u]).sum()) / to_f64(reaching.len()))
    };
    let metrics_skipped = if reaching.is_empty() {
        let because = "no node can take a tie, so there is no node to average over";
        vec![
            SkippedMetric::undefined("wanted_degree", because),
            SkippedMetric::undefined("mean_degree", because),
        ]
    } else {
        Vec::new()
    };

    let mut mixing = BTreeMap::new();
    for (name, (names, per_node)) in &codes {
        let measured = attribute_mixing(&edges, per_node)?;
        let target = request.mixing.get(*name).map(|t| target_within(t, names));
        mixing.insert(
            (*name).to_string(),
            AttributeReport {
                target,
                within: measured.map(|m| m.within),
                random: measured.map(|m| m.random),
                r: measured.and_then(|m| m.r),
            },
        );
    }

    let clustering = ClusteringReport {
        target: request.clustering,
        transitivity: if request.directed {
            None
        } else {
            transitivity(n, &edges)
        },
    };
    Ok(MixingGraph {
        wanted_degree: mean(&wanted),
        mean_degree: mean(&degree),
        directed: request.directed,
        edges,
        strengths,
        mixing,
        clustering,
        metrics_skipped,
    })
}

/// Undirected ties: blocks, fitted tie budgets between blocks, placement.
fn undirected_ties(
    request: &MixingRequest,
    codes: &Codes<'_>,
    wanted: &[usize],
    groups: &[Option<usize>],
    rng: &mut ChaCha8Rng,
) -> Result<Vec<(usize, usize)>, SynthGraphError> {
    let n = request.nodes;
    // Blocks: nodes sharing all their targeted categories.
    let targeted: Vec<&str> = request.mixing.keys().map(String::as_str).collect();
    let mut block_index: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
    let mut block_of = vec![0usize; n];
    for (node, block) in block_of.iter_mut().enumerate() {
        let key: Vec<usize> = targeted.iter().map(|a| codes[a].1[node]).collect();
        let next = block_index.len();
        *block = *block_index.entry(key).or_insert(next);
    }
    let n_blocks = block_index.len();
    if n_blocks.saturating_mul(n_blocks) > MAX_MIXING_BLOCKS_SQ {
        return Err(SynthGraphError::InvalidParameter(format!(
            "mixing_graph induced {n_blocks} attribute-combination blocks ({} matrix entries > {MAX_MIXING_BLOCKS_SQ}); reduce the number of targeted attributes or categories",
            n_blocks.saturating_mul(n_blocks)
        )));
    }
    let mut labels = vec![Vec::new(); n_blocks];
    for (key, &b) in &block_index {
        labels[b].clone_from(key);
    }
    let mut members = vec![Vec::new(); n_blocks];
    let mut stubs = vec![0.0; n_blocks];
    for node in 0..n {
        members[block_of[node]].push(node);
        stubs[block_of[node]] += to_f64(wanted[node]);
    }

    // Target matrix of every targeted attribute, over its categories.
    let total: f64 = stubs.iter().sum();
    if total / 2.0 > to_f64(crate::sampling::MAX_GENERATED_EDGES) {
        return Err(SynthGraphError::InvalidParameter(format!(
            "projected mixing_graph edge count (~{:.0}) exceeds MAX_GENERATED_EDGES ({})",
            total / 2.0,
            crate::sampling::MAX_GENERATED_EDGES
        )));
    }
    let mut targets = Vec::new();
    for (a, name) in targeted.iter().enumerate() {
        let names = &codes[name].0;
        let mut shares = vec![0.0; names.len()];
        if total > 0.0 {
            for (b, label) in labels.iter().enumerate() {
                shares[label[a]] += stubs[b] / total;
            }
        }
        targets.push(target_matrix(&request.mixing[*name], names, &shares)?);
    }

    let expected = fit(&stubs, &labels, &targets);
    Ok(place(&expected, &members, &block_of, wanted, groups, rng))
}

/// The within share a target asks for.
fn target_within(target: &MixingTarget, names: &[String]) -> f64 {
    if let Some(w) = target.within {
        return w;
    }
    let has_name = |name: &String| names.binary_search(name).is_ok();
    let max_entry = target
        .matrix
        .iter()
        .flatten()
        .flat_map(|(u, row)| {
            row.iter()
                .filter(|(v, _)| has_name(u) && has_name(v))
                .map(|(_, &x)| x)
        })
        .fold(0.0_f64, f64::max);
    if max_entry <= 0.0 {
        return 0.0;
    }
    let (mut diagonal, mut total) = (0.0, 0.0);
    for (u, row) in target.matrix.iter().flatten() {
        if !has_name(u) {
            continue;
        }
        for (v, &x) in row {
            if has_name(v) {
                let scaled = x / max_entry;
                total += scaled;
                if u == v {
                    diagonal += scaled;
                }
            }
        }
    }
    if total > 0.0 {
        diagonal / total
    } else {
        0.0
    }
}

/// JSON in, JSON out: the entry point of the Python bindings.
///
/// # Errors
/// Returns [`SynthGraphError::Serialization`] for malformed JSON, and the
/// errors of [`generate_mixing_graph`].
pub fn generate_mixing_graph_json(request_json: &str) -> Result<String, SynthGraphError> {
    let request: MixingRequest = serde_json::from_str(request_json)?;
    Ok(serde_json::to_string(&generate_mixing_graph(&request)?)?)
}

fn validate(request: &MixingRequest) -> Result<(), SynthGraphError> {
    let n = request.nodes;
    let bad = |m: String| Err(SynthGraphError::InvalidParameter(m));
    for (name, values) in &request.attributes {
        if values.len() != n {
            return bad(format!(
                "attribute '{name}' has {} values for {n} nodes",
                values.len()
            ));
        }
    }
    if request.groups.as_ref().is_some_and(|g| g.len() != n) {
        return bad(format!("groups must have {n} entries"));
    }
    match (&request.degrees, request.mean_degree) {
        (Some(d), _) if d.len() != n => return bad(format!("degrees must have {n} entries")),
        (None, None) => return bad("give degrees or mean_degree".into()),
        (_, Some(m)) if !(m.is_finite() && m >= 0.0) => {
            return bad("mean_degree must be >= 0".into())
        }
        _ => {}
    }
    if !(request.degree_spread.is_finite() && request.degree_spread >= 0.0) {
        return bad("degree_spread must be >= 0".into());
    }
    for (name, t) in &request.mixing {
        if !request.attributes.contains_key(name) {
            return bad(format!(
                "mixing target for '{name}', which is not among the attributes"
            ));
        }
        match (t.within, &t.matrix) {
            (Some(w), None) if (0.0..=1.0).contains(&w) => {}
            (Some(_), None) => return bad(format!("'{name}': within must be in [0, 1]")),
            (None, Some(m))
                if m.values()
                    .flat_map(BTreeMap::values)
                    .all(|x| x.is_finite() && *x >= 0.0) => {}
            (None, Some(_)) => return bad(format!("'{name}': matrix shares must be >= 0")),
            _ => return bad(format!("'{name}': give exactly one of within and matrix")),
        }
    }
    if !(request.popularity_spread.is_finite() && request.popularity_spread >= 0.0) {
        return bad("popularity_spread must be >= 0".into());
    }
    match request.clustering {
        Some(_) if request.directed => {
            return bad("a clustering target is for undirected graphs".into())
        }
        Some(c) if !(0.0..=1.0).contains(&c) => return bad("clustering must be in [0, 1]".into()),
        _ => {}
    }
    if let Some(strength) = &request.strength {
        if !(strength.mean > 0.0 && strength.mean < 1.0) {
            return bad("strength mean must be in (0, 1)".into());
        }
        if !(strength.spread.is_finite() && strength.spread >= 0.0) {
            return bad("strength spread must be >= 0".into());
        }
        if let Some(name) = strength
            .same
            .keys()
            .find(|a| !request.attributes.contains_key(*a))
        {
            return bad(format!(
                "strength for '{name}', which is not among the attributes"
            ));
        }
        if let Some((name, val)) = strength.same.iter().find(|(_, v)| !v.is_finite()) {
            return bad(format!(
                "strength bonus for '{name}' must be finite, got {val}"
            ));
        }
    }
    Ok(())
}

/// Group index of every node; `None` for nodes that take no tie.
fn group_ids(request: &MixingRequest) -> Vec<Option<usize>> {
    let Some(groups) = &request.groups else {
        return vec![Some(0); request.nodes];
    };
    let mut index: BTreeMap<&str, usize> = BTreeMap::new();
    groups
        .iter()
        .map(|g| {
            g.as_deref().map(|name| {
                let next = index.len();
                *index.entry(name).or_insert(next)
            })
        })
        .collect()
}

/// Wanted degree of every node, capped by its group size minus one and by
/// `max_degree`. Drawn around `mean_degree` when `degrees` is not given.
fn wanted_degrees(
    request: &MixingRequest,
    groups: &[Option<usize>],
    rng: &mut ChaCha8Rng,
) -> Result<Vec<usize>, SynthGraphError> {
    let n = request.nodes;
    let mut sizes: HashMap<usize, usize> = HashMap::new();
    for g in groups.iter().flatten() {
        *sizes.entry(*g).or_insert(0) += 1;
    }
    let raw: Vec<usize> = if let Some(d) = &request.degrees {
        d.clone()
    } else {
        let mean = request.mean_degree.unwrap_or(0.0);
        if n == 0 || mean <= 0.0 {
            vec![0; n]
        } else {
            let spread = LogNormal::new(0.0, request.degree_spread)
                .map_err(|e| SynthGraphError::InvalidParameter(e.to_string()))?;
            let weights: Vec<f64> = (0..n).map(|_| spread.sample(rng)).collect();
            let mean_weight = weights.iter().sum::<f64>() / to_f64(n.max(1));
            if !mean_weight.is_finite() || mean_weight <= 0.0 {
                return Err(SynthGraphError::InvalidParameter(
                    "degree_spread produced non-finite log-normal weights".into(),
                ));
            }
            let cap = request.max_degree.unwrap_or(usize::MAX);
            return Ok((0..n)
                .map(|u| {
                    groups[u].map_or(0, |g| {
                        let limit = (sizes[&g] - 1).min(cap);
                        // Not `clamp(1.0, limit)`: `limit` is 0 for a node alone in its
                        // group or under `max_degree: 0`, and `clamp` panics when min > max.
                        let raw_d = (mean * weights[u] / mean_weight)
                            .round()
                            .max(1.0)
                            .min(to_f64(limit));
                        whole(raw_d).min(limit)
                    })
                })
                .collect());
        }
    };
    let cap = request.max_degree.unwrap_or(usize::MAX);
    Ok((0..n)
        .map(|u| groups[u].map_or(0, |g| raw[u].min(sizes[&g] - 1).min(cap)))
        .collect())
}

/// Target share of tie ends between every pair of categories, symmetric,
/// summing to 1, given the share of tie ends each category holds.
fn target_matrix(
    target: &MixingTarget,
    names: &[String],
    shares: &[f64],
) -> Result<Vec<Vec<f64>>, SynthGraphError> {
    let c = names.len();
    if let Some(matrix) = &target.matrix {
        let index: HashMap<&str, usize> = names
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        let max_entry = matrix
            .iter()
            .flat_map(|(u, row)| {
                row.iter()
                    .filter(|(v, _)| {
                        index.contains_key(u.as_str()) && index.contains_key(v.as_str())
                    })
                    .map(|(_, &x)| x)
            })
            .fold(0.0_f64, f64::max);
        if max_entry <= 0.0 {
            return Err(SynthGraphError::InvalidParameter(
                "a mixing matrix names no category present in the nodes".into(),
            ));
        }
        let mut m = vec![vec![0.0; c]; c];
        for (u, row) in matrix {
            for (v, &x) in row {
                if let (Some(&i), Some(&j)) = (index.get(u.as_str()), index.get(v.as_str())) {
                    let half = (x / max_entry) / 2.0;
                    m[i][j] += half;
                    m[j][i] += half;
                }
            }
        }
        let total: f64 = m.iter().flatten().sum();
        if total <= 0.0 || !total.is_finite() {
            return Err(SynthGraphError::InvalidParameter(
                "a mixing matrix names no category present in the nodes".into(),
            ));
        }
        return Ok(m
            .into_iter()
            .map(|row| row.into_iter().map(|x| x / total).collect())
            .collect());
    }

    let within = target.within.unwrap_or(0.0);
    let rate: f64 = shares.iter().map(|s| s * s).sum();
    let mixed = |u: usize, v: usize| shares[u] * shares[v];
    if within >= rate {
        // Move part of the random mixing onto the diagonal.
        let k = if rate < 1.0 {
            (within - rate) / (1.0 - rate)
        } else {
            0.0
        };
        return Ok((0..c)
            .map(|u| {
                (0..c)
                    .map(|v| {
                        (1.0 - k).mul_add(mixed(u, v), if u == v { k * shares[u] } else { 0.0 })
                    })
                    .collect()
            })
            .collect());
    }
    // Move part of the random mixing off the diagonal.
    let k = 1.0 - within / rate;
    let apart = across(shares);
    Ok((0..c)
        .map(|u| {
            (0..c)
                .map(|v| (1.0 - k).mul_add(mixed(u, v), k * apart[u][v]))
                .collect()
        })
        .collect())
}

/// Mixing with no tie inside a category, keeping each category's share.
/// Exact when no category holds more than half the tie ends.
fn across(shares: &[f64]) -> Vec<Vec<f64>> {
    let c = shares.len();
    let mut m: Vec<Vec<f64>> = (0..c)
        .map(|u| {
            (0..c)
                .map(|v| if u == v { 0.0 } else { shares[u] * shares[v] })
                .collect()
        })
        .collect();
    for _ in 0..200 {
        let f: Vec<f64> = (0..c)
            .map(|u| {
                let row: f64 = m[u].iter().sum();
                if row > 0.0 {
                    (shares[u] / row).sqrt()
                } else {
                    0.0
                }
            })
            .collect();
        for u in 0..c {
            for v in 0..c {
                m[u][v] *= f[u] * f[v];
            }
        }
    }
    m
}

/// Expected tie ends between blocks: keeps each block's stubs and comes as
/// close as it can to every attribute's target at once.
fn fit(stubs: &[f64], labels: &[Vec<usize>], targets: &[Vec<Vec<f64>>]) -> Vec<Vec<f64>> {
    let k = stubs.len();
    let total: f64 = stubs.iter().sum();
    if total <= 0.0 {
        return vec![vec![0.0; k]; k];
    }
    let mut e: Vec<Vec<f64>> = (0..k)
        .map(|i| (0..k).map(|j| stubs[i] * stubs[j] / total).collect())
        .collect();
    for _ in 0..FIT_ROUNDS {
        for (a, t) in targets.iter().enumerate() {
            let c = t.len();
            let mut now = vec![vec![0.0; c]; c];
            for i in 0..k {
                for j in 0..k {
                    now[labels[i][a]][labels[j][a]] += e[i][j];
                }
            }
            let scale: Vec<Vec<f64>> = (0..c)
                .map(|u| {
                    (0..c)
                        .map(|v| {
                            if now[u][v] > 0.0 {
                                t[u][v] * total / now[u][v]
                            } else {
                                0.0
                            }
                        })
                        .collect()
                })
                .collect();
            for i in 0..k {
                for j in 0..k {
                    e[i][j] *= scale[labels[i][a]][labels[j][a]];
                }
            }
        }
        let f: Vec<f64> = (0..k)
            .map(|i| {
                let row: f64 = e[i].iter().sum();
                if row > 0.0 {
                    (stubs[i] / row).sqrt()
                } else {
                    0.0
                }
            })
            .collect();
        for i in 0..k {
            for j in 0..k {
                e[i][j] *= f[i] * f[j];
            }
        }
    }
    e
}

/// Number of O(1) random draws attempted from a free-node pool before falling
/// back to a linear scan (only reached when a tiny or dense pool is nearly full).
const FAST_PICK_TRIES: usize = 8;

/// O(1) swap-remove pools of nodes that still have unused wanted degree (`degree[u] < wanted[u]`).
///
/// Every pool is built and mutated in deterministic order (never iterating a `HashMap`),
/// turning the per-tie scans of [`place`] from `O(N²)` into `O(N + E)` expected time.
struct FreePools {
    in_block: Vec<Vec<usize>>,
    pos_in_block: Vec<Option<usize>>,
    by_group: HashMap<(usize, usize), Vec<usize>>,
    pos_in_group: Vec<Option<usize>>,
    blocks_in_group: HashMap<usize, Vec<usize>>,
}

impl FreePools {
    fn new(members: &[Vec<usize>], wanted: &[usize], groups: &[Option<usize>]) -> Self {
        let n_nodes = wanted.len();
        let n_blocks = members.len();
        let mut in_block = vec![Vec::new(); n_blocks];
        let mut pos_in_block = vec![None; n_nodes];
        let mut by_group: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
        let mut pos_in_group = vec![None; n_nodes];
        let mut blocks_in_group: HashMap<usize, Vec<usize>> = HashMap::new();

        for (block_idx, block) in members.iter().enumerate() {
            for &u in block {
                let (Some(g), true) = (groups[u], wanted[u] > 0) else {
                    continue;
                };
                pos_in_block[u] = Some(in_block[block_idx].len());
                in_block[block_idx].push(u);

                let group_pool = by_group.entry((block_idx, g)).or_insert_with(|| {
                    blocks_in_group.entry(g).or_default().push(block_idx);
                    Vec::new()
                });
                pos_in_group[u] = Some(group_pool.len());
                group_pool.push(u);
            }
        }

        Self {
            in_block,
            pos_in_block,
            by_group,
            pos_in_group,
            blocks_in_group,
        }
    }

    /// Remove `u` from its block and `(block, group)` free pools in O(1).
    fn remove(&mut self, u: usize, block: usize, group: Option<usize>) {
        if let Some(idx) = self.pos_in_block[u].take() {
            let pool = &mut self.in_block[block];
            pool.swap_remove(idx);
            if let Some(&moved) = pool.get(idx) {
                self.pos_in_block[moved] = Some(idx);
            }
        }
        if let (Some(g), Some(idx)) = (group, self.pos_in_group[u].take()) {
            if let Some(pool) = self.by_group.get_mut(&(block, g)) {
                pool.swap_remove(idx);
                if let Some(&moved) = pool.get(idx) {
                    self.pos_in_group[moved] = Some(idx);
                }
            }
        }
    }
}

/// Pick a random valid partner `v != u` from `pool` not already tied to `u`.
/// Tries O(1) rejection draws first, falling back to a scan into `scratch` if dense.
fn pick_partner(
    u: usize,
    pool: &[usize],
    ties: &HashSet<(usize, usize)>,
    scratch: &mut Vec<usize>,
    rng: &mut ChaCha8Rng,
) -> Option<usize> {
    if pool.is_empty() {
        return None;
    }
    for _ in 0..FAST_PICK_TRIES {
        if let Some(&v) = pool.choose(rng) {
            if v != u && !ties.contains(&pair(u, v)) {
                return Some(v);
            }
        }
    }
    scratch.clear();
    scratch.extend(
        pool.iter()
            .copied()
            .filter(|&v| v != u && !ties.contains(&pair(u, v))),
    );
    scratch.choose(rng).copied()
}

/// Choose a partner for `u` during Phase 2 (filling), weighting blocks in `O(K)`
/// and only falling back to an exact node scan when a tight pool hits existing ties.
#[allow(clippy::too_many_arguments)]
fn pick_fill_partner(
    u: usize,
    group: usize,
    block_of: &[usize],
    pools: &FreePools,
    ties: &HashSet<(usize, usize)>,
    placed: &[Vec<f64>],
    budget: impl Fn(usize, usize) -> f64,
    block_weights: &mut Vec<(usize, f64)>,
    candidates: &mut Vec<(usize, f64)>,
    rng: &mut ChaCha8Rng,
) -> Option<usize> {
    let group_blocks = pools.blocks_in_group.get(&group)?;
    let bu = block_of[u];
    block_weights.clear();
    for &bv in group_blocks {
        let Some(vs) = pools.by_group.get(&(bv, group)) else {
            continue;
        };
        let avail = vs
            .len()
            .saturating_sub(usize::from(bu == bv && pools.pos_in_group[u].is_some()));
        if avail == 0 {
            continue;
        }
        let (ba, bb) = pair(bu, bv);
        let target = budget(ba, bb);
        if target > 0.0 {
            let short = (target - placed[ba][bb]).max(0.0);
            block_weights.push((bv, to_f64(avail) * 1e-3f64.mul_add(target, short)));
        }
    }
    if let Ok(pick) = WeightedIndex::new(block_weights.iter().map(|c| c.1)) {
        let bv = block_weights[pick.sample(rng)].0;
        if let Some(vs) = pools.by_group.get(&(bv, group)) {
            for _ in 0..FAST_PICK_TRIES {
                if let Some(&v) = vs.choose(rng) {
                    if v != u && !ties.contains(&pair(u, v)) {
                        return Some(v);
                    }
                }
            }
        }
    }
    // Dense/saturated fallback: scan remaining free nodes across eligible blocks.
    candidates.clear();
    for &(bv, _) in block_weights.iter() {
        let (ba, bb) = pair(bu, bv);
        let target = budget(ba, bb);
        let short = (target - placed[ba][bb]).max(0.0);
        let weight = 1e-3f64.mul_add(target, short);
        if let Some(vs) = pools.by_group.get(&(bv, group)) {
            candidates.extend(
                vs.iter()
                    .copied()
                    .filter(|&v| v != u && !ties.contains(&pair(u, v)))
                    .map(|v| (v, weight)),
            );
        }
    }
    let pick = WeightedIndex::new(candidates.iter().map(|c| c.1)).ok()?;
    Some(candidates[pick.sample(rng)].0)
}

/// Places the ties in two passes, only between nodes of the same group and
/// never beyond a node's wanted degree.
///
/// 1. Budgets: about `expected[i][j]` ties between blocks `i` and `j`.
/// 2. Filling: degrees still wanted (a household rarely holds exactly the mix
///    the budgets assume) are filled between block pairs the targets allow
///    (`expected > 0`, so a `within = 0` stays exact), preferring the pairs
///    still furthest below their budget.
fn place(
    expected: &[Vec<f64>],
    members: &[Vec<usize>],
    block_of: &[usize],
    wanted: &[usize],
    groups: &[Option<usize>],
    rng: &mut ChaCha8Rng,
) -> Vec<(usize, usize)> {
    let n_blocks = members.len();
    let budget = |i: usize, j: usize| {
        if i == j {
            expected[i][i] / 2.0
        } else {
            expected[i][j]
        }
    };
    let mut placed = vec![vec![0.0f64; n_blocks]; n_blocks];
    let mut degree = vec![0usize; wanted.len()];
    let mut ties: HashSet<(usize, usize)> = HashSet::new();
    let mut pools = FreePools::new(members, wanted, groups);

    // 1. Budgets.
    let mut pairs: Vec<(usize, usize)> = (0..n_blocks)
        .flat_map(|i| (i..n_blocks).map(move |j| (i, j)))
        .collect();
    pairs.shuffle(rng);
    let mut others: Vec<usize> = Vec::new();
    for (i, j) in pairs {
        let target = budget(i, j);
        let count = whole(target.floor()) + usize::from(rng.gen::<f64>() < target - target.floor());
        'ties: for _ in 0..count {
            for _ in 0..PLACE_TRIES {
                let Some(&u) = pools.in_block[i].choose(rng) else {
                    break 'ties;
                };
                let Some(g) = groups[u] else { continue };
                let Some(vs) = pools.by_group.get(&(j, g)) else {
                    continue;
                };
                if let Some(v) = pick_partner(u, vs, &ties, &mut others, rng) {
                    add_tie(u, v, block_of, &mut ties, &mut degree, &mut placed);
                    if degree[u] >= wanted[u] {
                        pools.remove(u, block_of[u], groups[u]);
                    }
                    if degree[v] >= wanted[v] {
                        pools.remove(v, block_of[v], groups[v]);
                    }
                    break;
                }
            }
        }
    }

    // 2. Filling.
    let mut order: Vec<usize> = (0..wanted.len())
        .filter(|&u| degree[u] < wanted[u] && groups[u].is_some())
        .collect();
    order.shuffle(rng);
    let mut block_weights: Vec<(usize, f64)> = Vec::new();
    let mut candidates: Vec<(usize, f64)> = Vec::new();
    for u in order {
        let Some(g) = groups[u] else { continue };
        while degree[u] < wanted[u] {
            let Some(v) = pick_fill_partner(
                u,
                g,
                block_of,
                &pools,
                &ties,
                &placed,
                budget,
                &mut block_weights,
                &mut candidates,
                rng,
            ) else {
                break;
            };
            add_tie(u, v, block_of, &mut ties, &mut degree, &mut placed);
            if degree[u] >= wanted[u] {
                pools.remove(u, block_of[u], groups[u]);
            }
            if degree[v] >= wanted[v] {
                pools.remove(v, block_of[v], groups[v]);
            }
        }
    }

    let mut edges: Vec<(usize, usize)> = ties.into_iter().collect();
    edges.sort_unstable();
    edges
}

fn add_tie(
    u: usize,
    v: usize,
    block_of: &[usize],
    ties: &mut HashSet<(usize, usize)>,
    degree: &mut [usize],
    placed: &mut [Vec<f64>],
) {
    ties.insert(pair(u, v));
    degree[u] += 1;
    degree[v] += 1;
    let (i, j) = pair(block_of[u], block_of[v]);
    placed[i][j] += 1.0;
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "non-finite and negative inputs return 0; large values clamp to usize::MAX"
)]
fn whole(x: f64) -> usize {
    if !x.is_finite() || x <= 0.0 {
        0
    } else if x >= to_f64(usize::MAX) {
        usize::MAX
    } else {
        x as usize
    }
}

// ── Clustering ──────────────────────────────────────────────────────────────

/// Checks whether applying `changes` keeps every attribute's mixing distance
/// within `slack`, writing the updated distances into `new_distance`.
fn check_rewire_slack(
    labels: &[&[usize]],
    moved: &[HashMap<(usize, usize), i64>],
    distance: &[i64],
    changes: &[(usize, usize, i64); 4],
    slack: f64,
    new_distance: &mut [i64],
) -> bool {
    for (a, l) in labels.iter().enumerate() {
        let mut local = [((0usize, 0usize), 0i64); 4];
        let mut local_len = 0usize;
        for &(p, q, sign) in changes {
            let cell = pair(l[p], l[q]);
            if let Some(slot) = local[..local_len].iter_mut().find(|(c, _)| *c == cell) {
                slot.1 += sign;
            } else {
                local[local_len] = (cell, sign);
                local_len += 1;
            }
        }
        let next_d = local[..local_len]
            .iter()
            .fold(distance[a], |sum, &(cell, delta)| {
                let before = moved[a].get(&cell).copied().unwrap_or(0);
                sum + (before + delta).abs() - before.abs()
            });
        if to_f64(whole_i64(next_d)) > slack {
            return false;
        }
        new_distance[a] = next_d;
    }
    true
}

/// Rewires ties to close triangles until the transitivity reaches `target`.
///
/// One step: `v` and `w` share a neighbour (the hub) but no tie; ties `v-x`
/// and `w-y` become `v-w` and `x-y`. Every degree stays the same, and so do
/// the groups (all ties stay inside a group, so the hub, `v`, `w`, `x` and `y`
/// share one). A step is kept when it adds triangles and leaves the pairs of
/// categories of every targeted attribute (`labels`) within `MIX_SLACK` of
/// what they were.
fn close_triangles(
    edges: Vec<(usize, usize)>,
    nodes: usize,
    target: f64,
    labels: &[&[usize]],
    rng: &mut ChaCha8Rng,
) -> Vec<(usize, usize)> {
    let mut ties: HashSet<(usize, usize)> = edges.iter().copied().collect();
    let mut adjacent = vec![Vec::new(); nodes];
    for &(a, b) in &edges {
        adjacent[a].push(b);
        adjacent[b].push(a);
    }
    let common = |adjacent: &[Vec<usize>], ties: &HashSet<(usize, usize)>, a: usize, b: usize| {
        let (short, other) = if adjacent[a].len() <= adjacent[b].len() {
            (&adjacent[a], b)
        } else {
            (&adjacent[b], a)
        };
        short
            .iter()
            .filter(|&&c| c != other && ties.contains(&pair(other, c)))
            .count()
    };
    let paths: f64 = adjacent
        .iter()
        .map(|vs| to_f64(vs.len() * vs.len().saturating_sub(1) / 2))
        .sum();
    let mut triangles: usize = edges
        .iter()
        .map(|&(a, b)| common(&adjacent, &ties, a, b))
        .sum::<usize>()
        / 3;
    let hubs: Vec<usize> = (0..nodes).filter(|&h| adjacent[h].len() >= 2).collect();
    if hubs.is_empty() {
        return edges;
    }
    // Change, per attribute, in the count of ties of each pair of categories.
    let mut moved: Vec<HashMap<(usize, usize), i64>> = vec![HashMap::new(); labels.len()];
    let mut distance = vec![0i64; labels.len()];
    let mut new_distance = vec![0i64; labels.len()];
    let slack = MIX_SLACK * to_f64(edges.len());

    for _ in 0..REWIRE_TRIES * edges.len() {
        if 3.0 * to_f64(triangles) >= target * paths {
            break;
        }
        let hub = *hubs.choose(rng).unwrap_or(&0);
        let mut two = adjacent[hub].choose_multiple(rng, 2).copied();
        let (Some(v), Some(w)) = (two.next(), two.next()) else {
            continue;
        };
        if ties.contains(&pair(v, w)) {
            continue;
        }
        let Some(&x) = adjacent[v].choose(rng) else {
            continue;
        };
        let Some(&y) = adjacent[w].choose(rng) else {
            continue;
        };
        if x == hub || x == w || y == hub || y == v || x == y || ties.contains(&pair(x, y)) {
            continue;
        }
        // The mixing first: it is cheaper.
        let changes = [(v, x, -1i64), (w, y, -1i64), (v, w, 1i64), (x, y, 1i64)];
        if !check_rewire_slack(
            labels,
            &moved,
            &distance,
            &changes,
            slack,
            &mut new_distance,
        ) {
            continue;
        }
        // Then the triangles, removing and adding one tie at a time.
        let mut lost = common(&adjacent, &ties, v, x);
        remove_tie(v, x, &mut adjacent, &mut ties);
        lost += common(&adjacent, &ties, w, y);
        remove_tie(w, y, &mut adjacent, &mut ties);
        let mut gained = common(&adjacent, &ties, v, w);
        insert_tie(v, w, &mut adjacent, &mut ties);
        gained += common(&adjacent, &ties, x, y);
        insert_tie(x, y, &mut adjacent, &mut ties);
        if gained > lost {
            triangles = triangles + gained - lost;
            for (a, l) in labels.iter().enumerate() {
                for &(p, q, sign) in &changes {
                    *moved[a].entry(pair(l[p], l[q])).or_insert(0) += sign;
                }
            }
            distance.copy_from_slice(&new_distance);
        } else {
            remove_tie(x, y, &mut adjacent, &mut ties);
            remove_tie(v, w, &mut adjacent, &mut ties);
            insert_tie(w, y, &mut adjacent, &mut ties);
            insert_tie(v, x, &mut adjacent, &mut ties);
        }
    }
    let mut edges: Vec<(usize, usize)> = ties.into_iter().collect();
    edges.sort_unstable();
    edges
}

fn remove_tie(a: usize, b: usize, adjacent: &mut [Vec<usize>], ties: &mut HashSet<(usize, usize)>) {
    ties.remove(&pair(a, b));
    for (from, to) in [(a, b), (b, a)] {
        if let Some(i) = adjacent[from].iter().position(|&c| c == to) {
            adjacent[from].swap_remove(i);
        }
    }
}

fn insert_tie(a: usize, b: usize, adjacent: &mut [Vec<usize>], ties: &mut HashSet<(usize, usize)>) {
    ties.insert(pair(a, b));
    adjacent[a].push(b);
    adjacent[b].push(a);
}

fn whole_i64(x: i64) -> usize {
    usize::try_from(x).unwrap_or(0)
}

// ── Directed ties ───────────────────────────────────────────────────────────

/// One targeted attribute of a directed graph.
struct Follow<'a> {
    /// Category of every node.
    labels: &'a [usize],
    /// Target within share, or
    within: Option<f64>,
    /// target share of ties per pair of categories, follower first.
    goal: Option<Vec<Vec<f64>>>,
    /// Weight factor per pair of categories, follower first.
    factors: Vec<Vec<f64>>,
}

impl Follow<'_> {
    /// One round of fitting, given the expected ties `now` per pair of categories.
    fn refit(&mut self, now: &[Vec<f64>]) {
        let total: f64 = now.iter().flatten().sum();
        if total <= 0.0 {
            return;
        }
        let c = self.factors.len();
        if let Some(goal) = &self.goal {
            let goal_total: f64 = goal.iter().flatten().sum();
            for i in 0..c {
                for j in 0..c {
                    self.factors[i][j] *= if now[i][j] > 0.0 && goal_total > 0.0 {
                        (goal[i][j] / goal_total) / (now[i][j] / total)
                    } else {
                        0.0
                    };
                }
            }
        } else if let Some(w) = self.within {
            let share: f64 = (0..c).map(|i| now[i][i]).sum::<f64>() / total;
            for (i, row) in self.factors.iter_mut().enumerate() {
                for (j, f) in row.iter_mut().enumerate() {
                    if i == j && share > 0.0 {
                        *f *= w / share;
                    } else if i != j && share < 1.0 {
                        *f *= (1.0 - w) / (1.0 - share);
                    }
                }
            }
        }
        // Renormalise by max finite factor each round so relative weights stay exact
        // without overflowing to +inf over 30 multiplicative rounds.
        let max_f = self
            .factors
            .iter()
            .flatten()
            .copied()
            .filter(|v| v.is_finite())
            .fold(0.0_f64, f64::max);
        if max_f > 0.0 {
            for f in self.factors.iter_mut().flatten() {
                if f.is_finite() {
                    *f /= max_f;
                } else {
                    *f = 1.0;
                }
            }
        }
    }
}

fn build_directed_goal_matrix(
    names: &[String],
    matrix: &BTreeMap<String, BTreeMap<String, f64>>,
) -> Result<Vec<Vec<f64>>, SynthGraphError> {
    let c = names.len();
    let index: HashMap<&str, usize> = names
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();
    let max_entry = matrix
        .iter()
        .flat_map(|(u, row)| {
            row.iter()
                .filter(|(v, _)| index.contains_key(u.as_str()) && index.contains_key(v.as_str()))
                .map(|(_, &x)| x)
        })
        .fold(0.0_f64, f64::max);
    if max_entry <= 0.0 {
        return Err(SynthGraphError::InvalidParameter(
            "a mixing matrix names no category present in the nodes".into(),
        ));
    }
    let mut m = vec![vec![0.0; c]; c];
    for (u, row) in matrix {
        for (v, &x) in row {
            if let (Some(&i), Some(&j)) = (index.get(u.as_str()), index.get(v.as_str())) {
                m[i][j] += x / max_entry;
            }
        }
    }
    let goal_total: f64 = m.iter().flatten().sum();
    if goal_total <= 0.0 || !goal_total.is_finite() {
        return Err(SynthGraphError::InvalidParameter(
            "a mixing matrix names no category present in the nodes".into(),
        ));
    }
    Ok(m)
}

/// Directed ties: each node follows its wanted degree of others in its group,
/// drawn without replacement with weight `popularity[v] x factors(u, v)`.
/// The factors (one per targeted attribute and pair of categories, follower
/// first) are fitted so that the expected ties meet every target.
fn build_directed_follows<'a>(
    request: &MixingRequest,
    codes: &'a Codes<'_>,
) -> Result<Vec<Follow<'a>>, SynthGraphError> {
    let mut targeted = Vec::with_capacity(request.mixing.len());
    for (name, target) in &request.mixing {
        let (names, per_node) = &codes[name.as_str()];
        let c = names.len();
        if plekton_kernels::budget::check_quadratic_budget(c, MAX_MIXING_BLOCKS_SQ).is_none() {
            return Err(SynthGraphError::InvalidParameter(format!(
                "directed mixing attribute '{name}' has {c} categories ({} matrix entries > {MAX_MIXING_BLOCKS_SQ})",
                c.saturating_mul(c)
            )));
        }
        let goal = target
            .matrix
            .as_ref()
            .map(|matrix| build_directed_goal_matrix(names, matrix))
            .transpose()?;
        targeted.push(Follow {
            labels: per_node,
            within: target.within,
            goal,
            factors: vec![vec![1.0; c]; c],
        });
    }
    Ok(targeted)
}

/// Members and popularity distribution for one `(group, attribute-block)` cell.
struct DirectedGroupBlock {
    block_id: usize,
    members: Vec<usize>,
    pop_sum: f64,
    member_dist: Option<WeightedIndex<f64>>,
}

/// `(block_labels, per_group_blocks)` for directed mixing IPF and sampling.
type DirectedBlocks = (Vec<Vec<usize>>, Vec<Vec<DirectedGroupBlock>>);

fn build_directed_blocks(
    n: usize,
    groups: &[Option<usize>],
    popularity: &[f64],
    targeted: &[Follow<'_>],
) -> Result<DirectedBlocks, SynthGraphError> {
    let mut block_index: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
    let mut block_of = vec![0usize; n];
    for (u, blk) in block_of.iter_mut().enumerate() {
        if groups[u].is_none() {
            continue;
        }
        let key: Vec<usize> = targeted.iter().map(|t| t.labels[u]).collect();
        let next = block_index.len();
        *blk = *block_index.entry(key).or_insert(next);
    }
    let n_blocks = block_index.len();
    if plekton_kernels::budget::check_quadratic_budget(n_blocks, MAX_MIXING_BLOCKS_SQ).is_none() {
        return Err(SynthGraphError::InvalidParameter(format!(
            "directed mixing_graph induced {n_blocks} attribute-combination blocks ({} matrix entries > {MAX_MIXING_BLOCKS_SQ}); reduce the number of targeted attributes or categories",
            n_blocks.saturating_mul(n_blocks)
        )));
    }
    let mut block_labels = vec![Vec::new(); n_blocks];
    for (key, &b) in &block_index {
        block_labels[b].clone_from(key);
    }

    let mut by_group_block: BTreeMap<usize, BTreeMap<usize, Vec<usize>>> = BTreeMap::new();
    for (u, g) in groups.iter().enumerate() {
        if let Some(g) = *g {
            by_group_block
                .entry(g)
                .or_default()
                .entry(block_of[u])
                .or_default()
                .push(u);
        }
    }

    let mut group_blocks = Vec::with_capacity(by_group_block.len());
    for blocks_in_g in by_group_block.into_values() {
        let mut cells = Vec::with_capacity(blocks_in_g.len());
        for (block_id, members) in blocks_in_g {
            let pop_sum: f64 = members.iter().map(|&v| popularity[v]).sum();
            let member_dist = WeightedIndex::new(members.iter().map(|&v| popularity[v])).ok();
            cells.push(DirectedGroupBlock {
                block_id,
                members,
                pop_sum,
                member_dist,
            });
        }
        group_blocks.push(cells);
    }
    Ok((block_labels, group_blocks))
}

fn block_factor(
    targeted: &[Follow<'_>],
    block_labels: &[Vec<usize>],
    src_block: usize,
    dst_block: usize,
) -> f64 {
    targeted.iter().enumerate().fold(1.0_f64, |w, (a, t)| {
        w * t.factors[block_labels[src_block][a]][block_labels[dst_block][a]]
    })
}

fn fit_directed_ipf(
    group_blocks: &[Vec<DirectedGroupBlock>],
    block_labels: &[Vec<usize>],
    popularity: &[f64],
    wanted: &[usize],
    targeted: &mut [Follow<'_>],
) {
    let mut dst_w: Vec<f64> = Vec::new();
    for _ in 0..if targeted.is_empty() { 0 } else { FIT_ROUNDS } {
        let mut now: Vec<Vec<Vec<f64>>> = targeted
            .iter()
            .map(|t| vec![vec![0.0; t.factors.len()]; t.factors.len()])
            .collect();
        for cells in group_blocks {
            for (si, src_cell) in cells.iter().enumerate() {
                dst_w.clear();
                let mut base_z = 0.0_f64;
                let mut self_f = 0.0_f64;
                for (di, dst_cell) in cells.iter().enumerate() {
                    let f =
                        block_factor(targeted, block_labels, src_cell.block_id, dst_cell.block_id);
                    if di == si {
                        self_f = f;
                    }
                    let w = f * dst_cell.pop_sum;
                    base_z += w;
                    dst_w.push(w);
                }
                if base_z <= 0.0 {
                    continue;
                }
                let mut scale_sum = 0.0_f64;
                let mut self_scale_sum = 0.0_f64;
                for &u in &src_cell.members {
                    if wanted[u] == 0 {
                        continue;
                    }
                    let z_u = self_f.mul_add(-popularity[u], base_z);
                    if z_u > 0.0 {
                        let s = to_f64(wanted[u]) / z_u;
                        scale_sum += s;
                        self_scale_sum = s.mul_add(popularity[u], self_scale_sum);
                    }
                }
                if scale_sum <= 0.0 {
                    continue;
                }
                for (di, dst_cell) in cells.iter().enumerate() {
                    let contrib = if di == si {
                        (self_f * scale_sum.mul_add(src_cell.pop_sum, -self_scale_sum)).max(0.0)
                    } else {
                        scale_sum * dst_w[di]
                    };
                    if contrib > 0.0 {
                        for (a, mat) in now.iter_mut().enumerate() {
                            let lu = block_labels[src_cell.block_id][a];
                            let lv = block_labels[dst_cell.block_id][a];
                            mat[lu][lv] += contrib;
                        }
                    }
                }
            }
        }
        for (t, now) in targeted.iter_mut().zip(&now) {
            t.refit(now);
        }
    }
}

fn directed_ties(
    request: &MixingRequest,
    codes: &Codes<'_>,
    wanted: &[usize],
    groups: &[Option<usize>],
    rng: &mut ChaCha8Rng,
) -> Result<Vec<(usize, usize)>, SynthGraphError> {
    let n = request.nodes;
    let spread = LogNormal::new(0.0, request.popularity_spread)
        .map_err(|e| SynthGraphError::InvalidParameter(e.to_string()))?;
    let mut popularity: Vec<f64> = (0..n).map(|_| spread.sample(rng)).collect();
    if popularity.iter().any(|p| !p.is_finite()) {
        return Err(SynthGraphError::InvalidParameter(
            "popularity_spread produced non-finite log-normal weights".into(),
        ));
    }
    let max_pop = popularity.iter().copied().fold(0.0_f64, f64::max);
    if max_pop > 0.0 {
        for p in &mut popularity {
            *p /= max_pop;
        }
    }

    let mut targeted = build_directed_follows(request, codes)?;
    let (block_labels, group_blocks) = build_directed_blocks(n, groups, &popularity, &targeted)?;

    let projected_edges: usize = group_blocks
        .iter()
        .map(|cells| {
            let g_size: usize = cells.iter().map(|c| c.members.len()).sum();
            let cap = g_size.saturating_sub(1);
            cells
                .iter()
                .flat_map(|c| c.members.iter())
                .map(|&u| wanted[u].min(cap))
                .fold(0usize, usize::saturating_add)
        })
        .fold(0usize, usize::saturating_add);
    if projected_edges > crate::sampling::MAX_GENERATED_EDGES {
        return Err(SynthGraphError::InvalidParameter(format!(
            "projected directed mixing_graph edge count ({projected_edges}) exceeds MAX_GENERATED_EDGES ({})",
            crate::sampling::MAX_GENERATED_EDGES
        )));
    }

    fit_directed_ipf(
        &group_blocks,
        &block_labels,
        &popularity,
        wanted,
        &mut targeted,
    );
    sample_directed_edges(
        &group_blocks,
        &block_labels,
        &popularity,
        &targeted,
        wanted,
        projected_edges,
        rng,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal exact fallback sampler for dense directed nodes"
)]
fn sample_node_remaining_exact(
    u: usize,
    want: usize,
    cells: &[DirectedGroupBlock],
    factors: &[f64],
    popularity: &[f64],
    picked: &mut HashSet<usize>,
    edges: &mut Vec<(usize, usize)>,
    rng: &mut ChaCha8Rng,
) {
    let mut candidates: Vec<(usize, f64)> = Vec::new();
    let mut pending_zero: Vec<(usize, &f64)> = Vec::new();
    let zero = 0.0_f64;

    loop {
        if picked.len() >= want {
            return;
        }
        candidates.clear();
        for (di, dst_cell) in cells.iter().enumerate() {
            let f = factors[di];
            if f <= 0.0 || !f.is_finite() {
                continue;
            }
            for &v in &dst_cell.members {
                if v != u && !picked.contains(&v) {
                    let w = f * popularity[v];
                    if w > 0.0 && w.is_finite() {
                        candidates.push((v, w));
                    }
                }
            }
        }
        let need = want - picked.len();
        if candidates.is_empty() {
            return;
        }
        if need >= candidates.len() {
            for &(v, _) in &candidates {
                if picked.insert(v) {
                    edges.push((u, v));
                }
            }
            return;
        }
        let max_w = candidates.iter().map(|c| c.1).fold(0.0_f64, f64::max);
        let Ok(mut dist) = WeightedIndex::new(candidates.iter().map(|c| c.1 / max_w)) else {
            return;
        };
        pending_zero.clear();
        let mut misses = 0usize;
        let mut rebuilt = false;
        while picked.len() < want {
            let idx = dist.sample(rng);
            let v = candidates[idx].0;
            if picked.insert(v) {
                edges.push((u, v));
                pending_zero.push((idx, &zero));
                misses = 0;
            } else {
                misses += 1;
                if misses >= 4 {
                    pending_zero.sort_unstable_by_key(|&(i, _)| i);
                    pending_zero.dedup_by_key(|(i, _)| *i);
                    if dist.update_weights(&pending_zero).is_err() {
                        rebuilt = true;
                        break;
                    }
                    pending_zero.clear();
                    misses = 0;
                }
            }
        }
        if !rebuilt {
            return;
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal per-node directed sampling step"
)]
fn sample_directed_for_node(
    u: usize,
    si: usize,
    want: usize,
    avail: usize,
    cells: &[DirectedGroupBlock],
    factors: &[f64],
    popularity: &[f64],
    block_weights: &mut Vec<f64>,
    picked: &mut HashSet<usize>,
    edges: &mut Vec<(usize, usize)>,
    rng: &mut ChaCha8Rng,
) {
    if want >= avail {
        for (di, dst_cell) in cells.iter().enumerate() {
            if factors[di] <= 0.0 {
                continue;
            }
            for &v in &dst_cell.members {
                if v != u && popularity[v] > 0.0 {
                    edges.push((u, v));
                }
            }
        }
        return;
    }

    block_weights.clear();
    for (di, dst_cell) in cells.iter().enumerate() {
        let w = if di == si {
            let has_other_pos = dst_cell.members.len() > 1
                && dst_cell.pop_sum > 0.0
                && (dst_cell.pop_sum > popularity[u]
                    || dst_cell
                        .members
                        .iter()
                        .any(|&v| v != u && popularity[v] > 0.0));
            if has_other_pos {
                // Keep full `pop_sum` so rejecting `v == u` on `member_dist`
                // produces exact target weight `factors[di] * popularity[v]`.
                factors[di] * dst_cell.pop_sum
            } else {
                0.0
            }
        } else {
            factors[di] * dst_cell.pop_sum
        };
        block_weights.push(if w.is_finite() && w > 0.0 { w } else { 0.0 });
    }
    let Ok(block_dist) = WeightedIndex::new(&*block_weights) else {
        return;
    };

    picked.clear();
    let mut misses = 0usize;
    while picked.len() < want {
        let di = block_dist.sample(rng);
        let picked_ok = cells[di].member_dist.as_ref().is_some_and(|member_dist| {
            let v = cells[di].members[member_dist.sample(rng)];
            if v != u && picked.insert(v) {
                edges.push((u, v));
                true
            } else {
                false
            }
        });
        if picked_ok {
            misses = 0;
        } else {
            misses += 1;
            if misses >= 8 {
                sample_node_remaining_exact(
                    u, want, cells, factors, popularity, picked, edges, rng,
                );
                break;
            }
        }
    }
}

fn sample_directed_edges(
    group_blocks: &[Vec<DirectedGroupBlock>],
    block_labels: &[Vec<usize>],
    popularity: &[f64],
    targeted: &[Follow<'_>],
    wanted: &[usize],
    projected_edges: usize,
    rng: &mut ChaCha8Rng,
) -> Result<Vec<(usize, usize)>, SynthGraphError> {
    let mut edges: Vec<(usize, usize)> = Vec::new();
    edges.try_reserve(projected_edges).map_err(|_| {
        SynthGraphError::GenerationFailed(format!(
            "cannot allocate {projected_edges} directed mixing edges"
        ))
    })?;
    let mut picked: HashSet<usize> = HashSet::new();
    let mut factors: Vec<f64> = Vec::new();
    let mut block_weights: Vec<f64> = Vec::new();

    for cells in group_blocks {
        for (si, src_cell) in cells.iter().enumerate() {
            factors.clear();
            let mut total_avail_all = 0usize;
            let mut self_f = 0.0_f64;
            for (di, dst_cell) in cells.iter().enumerate() {
                let f = block_factor(targeted, block_labels, src_cell.block_id, dst_cell.block_id);
                let f_clean = if f.is_finite() && f > 0.0 { f } else { 0.0 };
                if di == si {
                    self_f = f_clean;
                }
                if f_clean > 0.0 {
                    total_avail_all += dst_cell
                        .members
                        .iter()
                        .filter(|&&v| popularity[v] > 0.0)
                        .count();
                }
                factors.push(f_clean);
            }
            if total_avail_all == 0 {
                continue;
            }

            for &u in &src_cell.members {
                let want = wanted[u];
                if want == 0 {
                    continue;
                }
                let self_counted = usize::from(self_f > 0.0 && popularity[u] > 0.0);
                let avail = total_avail_all.saturating_sub(self_counted);
                if avail > 0 {
                    sample_directed_for_node(
                        u,
                        si,
                        want,
                        avail,
                        cells,
                        &factors,
                        popularity,
                        &mut block_weights,
                        &mut picked,
                        &mut edges,
                        rng,
                    );
                }
            }
        }
    }
    edges.sort_unstable();
    Ok(edges)
}

// ── Strengths ───────────────────────────────────────────────────────────────

/// Strength of every tie, see [`StrengthSpec`].
fn tie_strengths(
    spec: &StrengthSpec,
    edges: &[(usize, usize)],
    codes: &Codes<'_>,
    rng: &mut ChaCha8Rng,
) -> Result<Vec<f64>, SynthGraphError> {
    let noise = Normal::new(0.0, spec.spread)
        .map_err(|e| SynthGraphError::InvalidParameter(e.to_string()))?;
    let base = (spec.mean / (1.0 - spec.mean)).ln();
    Ok(edges
        .iter()
        .map(|&(a, b)| {
            let alike: f64 = spec
                .same
                .iter()
                .filter(|(name, _)| {
                    let l = &codes[name.as_str()].1;
                    l[a] == l[b]
                })
                .map(|(_, bonus)| bonus)
                .sum();
            let x = base + noise.sample(rng) + alike;
            1.0 / (1.0 + (-x).exp())
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    type Result = std::result::Result<(), Box<dyn std::error::Error>>;

    fn labels(values: &[&str]) -> Vec<String> {
        values.iter().map(|s| (*s).to_string()).collect()
    }

    fn within(m: &[Vec<f64>]) -> f64 {
        (0..m.len()).map(|u| m[u][u]).sum()
    }

    #[test]
    fn within_target_keeps_category_shares() -> Result {
        let shares = [0.3, 0.3, 0.4];
        let names = labels(&["a", "b", "c"]);
        for w in [0.0, 0.2, 0.5, 0.9] {
            let m = target_matrix(
                &MixingTarget {
                    within: Some(w),
                    matrix: None,
                },
                &names,
                &shares,
            )?;
            assert!((within(&m) - w).abs() < 1e-6);
            for (u, share) in shares.iter().enumerate() {
                assert!((m[u].iter().sum::<f64>() - share).abs() < 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn matrix_target_is_symmetric_and_normalised() -> Result {
        let mut row = BTreeMap::new();
        row.insert("male".to_string(), 1.0);
        let mut matrix = BTreeMap::new();
        matrix.insert("female".to_string(), row);
        let names = labels(&["female", "male"]);
        let m = target_matrix(
            &MixingTarget {
                within: None,
                matrix: Some(matrix),
            },
            &names,
            &[0.5, 0.5],
        )?;
        assert!((m[0][1] - 0.5).abs() < 1e-12 && (m[1][0] - 0.5).abs() < 1e-12);
        assert!(within(&m).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn marriage_is_a_matching_across_sexes() -> Result {
        // Ten households of six: three women and three men each.
        let n = 60;
        let request = MixingRequest {
            nodes: n,
            seed: Some(1),
            attributes: BTreeMap::from([(
                "sex".to_string(),
                (0..n)
                    .map(|i| if i % 2 == 0 { "female" } else { "male" }.to_string())
                    .collect(),
            )]),
            groups: Some((0..n).map(|i| Some(format!("h{}", i / 6))).collect()),
            degrees: Some(vec![1; n]),
            max_degree: Some(1),
            mixing: BTreeMap::from([(
                "sex".to_string(),
                MixingTarget {
                    within: Some(0.0),
                    matrix: None,
                },
            )]),
            ..MixingRequest::default()
        };
        let graph = generate_mixing_graph(&request)?;
        assert_eq!(graph.edges.len(), n / 2);
        let mut seen = HashSet::new();
        for &(a, b) in &graph.edges {
            assert!(seen.insert(a) && seen.insert(b), "one partner each");
            assert_ne!(a % 2, b % 2, "a woman and a man");
            assert_eq!(a / 6, b / 6, "same household");
        }
        assert_eq!(graph.mixing["sex"].r, Some(-1.0));
        Ok(())
    }

    #[test]
    fn a_degree_cap_of_zero_gives_no_tie_instead_of_a_panic() -> Result {
        // Node 2 is alone in its group, so it can tie with nobody.
        let alone = MixingRequest {
            nodes: 3,
            seed: Some(1),
            groups: Some(vec![Some("a".into()), Some("a".into()), Some("b".into())]),
            mean_degree: Some(1.0),
            ..MixingRequest::default()
        };
        let graph = generate_mixing_graph(&alone)?;
        assert!(graph.edges.iter().all(|&(u, v)| u != 2 && v != 2));
        let capped = MixingRequest {
            nodes: 3,
            seed: Some(1),
            mean_degree: Some(2.0),
            max_degree: Some(0),
            ..MixingRequest::default()
        };
        assert_eq!(
            generate_mixing_graph(&capped)?.edges,
            Vec::<(usize, usize)>::new()
        );
        Ok(())
    }

    #[test]
    fn filling_completes_a_matching_under_a_clashing_target() -> Result {
        // Households of four: an older couple and a younger one, but the men are
        // all "old" and the women all "young", so `age within 0.9` cannot be met.
        let n = 80;
        let request = MixingRequest {
            nodes: n,
            seed: Some(4),
            attributes: BTreeMap::from([
                (
                    "sex".to_string(),
                    (0..n)
                        .map(|i| ["male", "female"][i % 2].to_string())
                        .collect(),
                ),
                (
                    "age".to_string(),
                    (0..n)
                        .map(|i| ["old", "young"][i % 2].to_string())
                        .collect(),
                ),
            ]),
            groups: Some((0..n).map(|i| Some(format!("h{}", i / 4))).collect()),
            degrees: Some(vec![1; n]),
            max_degree: Some(1),
            mixing: BTreeMap::from([
                (
                    "sex".to_string(),
                    MixingTarget {
                        within: Some(0.0),
                        matrix: None,
                    },
                ),
                (
                    "age".to_string(),
                    MixingTarget {
                        within: Some(0.9),
                        matrix: None,
                    },
                ),
            ]),
            ..MixingRequest::default()
        };
        let graph = generate_mixing_graph(&request)?;
        assert_eq!(graph.edges.len(), n / 2, "everyone married");
        assert_eq!(
            graph.mixing["sex"].within,
            Some(0.0),
            "never two of the same sex"
        );
        Ok(())
    }

    #[test]
    fn several_targets_met_at_once() -> Result {
        let n = 1000;
        let pick =
            |values: &[&str], i: usize, step: usize| values[(i / step) % values.len()].to_string();
        let request = MixingRequest {
            nodes: n,
            seed: Some(7),
            attributes: BTreeMap::from([
                (
                    "milieu".to_string(),
                    (0..n).map(|i| pick(&["a", "b", "c"], i, 1)).collect(),
                ),
                (
                    "age".to_string(),
                    (0..n)
                        .map(|i| pick(&["young", "middle", "old"], i, 3))
                        .collect(),
                ),
                (
                    "sex".to_string(),
                    (0..n).map(|i| pick(&["female", "male"], i, 9)).collect(),
                ),
            ]),
            mean_degree: Some(6.0),
            degree_spread: 0.5,
            mixing: BTreeMap::from([
                (
                    "milieu".to_string(),
                    MixingTarget {
                        within: Some(0.7),
                        matrix: None,
                    },
                ),
                (
                    "age".to_string(),
                    MixingTarget {
                        within: Some(0.5),
                        matrix: None,
                    },
                ),
                (
                    "sex".to_string(),
                    MixingTarget {
                        within: Some(0.2),
                        matrix: None,
                    },
                ),
            ]),
            ..MixingRequest::default()
        };
        let graph = generate_mixing_graph(&request)?;
        for (name, report) in &graph.mixing {
            let (target, got) = (
                report.target.ok_or("target")?,
                report.within.ok_or("within")?,
            );
            assert!(
                (target - got).abs() < 0.03,
                "{name}: target {target}, got {got}"
            );
        }
        assert!(
            graph.mixing["sex"].within < graph.mixing["sex"].random,
            "heterophilous on sex"
        );
        let (mean, wanted) = (
            graph.mean_degree.ok_or("mean_degree")?,
            graph.wanted_degree.ok_or("wanted_degree")?,
        );
        assert!((mean - wanted).abs() < 0.5);
        assert_eq!(graph.metrics_skipped, [] as [SkippedMetric; 0]);
        Ok(())
    }

    #[test]
    fn no_node_to_average_over_means_no_mean_degree() -> Result {
        // No node at all, then nodes that all want no tie (a degree drawn around
        // `mean_degree` is at least 1, so that takes explicit zero degrees): the
        // mean degrees are over nothing, so they are absent with their reason,
        // never a made-up 0.
        for request in [
            MixingRequest {
                nodes: 0,
                mean_degree: Some(3.0),
                ..MixingRequest::default()
            },
            MixingRequest {
                nodes: 5,
                degrees: Some(vec![0; 5]),
                ..MixingRequest::default()
            },
        ] {
            let graph = generate_mixing_graph(&request)?;
            assert_eq!(graph.edges, [] as [(usize, usize); 0]);
            assert_eq!(graph.wanted_degree, None);
            assert_eq!(graph.mean_degree, None);
            let skipped: Vec<&str> = graph
                .metrics_skipped
                .iter()
                .map(|skipped| skipped.metric.as_str())
                .collect();
            assert_eq!(skipped, ["wanted_degree", "mean_degree"]);
        }
        Ok(())
    }

    #[test]
    fn ties_stay_inside_groups() -> Result {
        let n = 40;
        let request = MixingRequest {
            nodes: n,
            seed: Some(3),
            groups: Some(
                (0..n)
                    .map(|i| (i % 5 != 0).then(|| format!("g{}", i % 2)))
                    .collect(),
            ),
            mean_degree: Some(4.0),
            ..MixingRequest::default()
        };
        let graph = generate_mixing_graph(&request)?;
        assert_ne!(graph.edges, [] as [(usize, usize); 0]);
        for &(a, b) in &graph.edges {
            assert_eq!(a % 2, b % 2);
            assert!(a % 5 != 0 && b % 5 != 0, "no group, no tie");
        }
        Ok(())
    }

    #[test]
    fn same_seed_same_graph() -> Result {
        let request = MixingRequest {
            nodes: 100,
            seed: Some(5),
            mean_degree: Some(3.0),
            ..MixingRequest::default()
        };
        assert_eq!(
            generate_mixing_graph(&request)?.edges,
            generate_mixing_graph(&request)?.edges
        );
        Ok(())
    }

    fn milieu(n: usize) -> BTreeMap<String, Vec<String>> {
        BTreeMap::from([(
            "milieu".to_string(),
            (0..n).map(|i| ["a", "b", "c"][i % 3].to_string()).collect(),
        )])
    }

    fn within_target(w: f64) -> MixingTarget {
        MixingTarget {
            within: Some(w),
            matrix: None,
        }
    }

    #[test]
    fn clustering_closes_triangles_keeping_degrees_and_mixing() -> Result {
        let n = 400;
        let plain = MixingRequest {
            nodes: n,
            seed: Some(2),
            attributes: milieu(n),
            mean_degree: Some(6.0),
            degree_spread: 0.4,
            mixing: BTreeMap::from([("milieu".to_string(), within_target(0.6))]),
            ..MixingRequest::default()
        };
        let clustered = MixingRequest {
            clustering: Some(0.3),
            ..plain.clone()
        };
        let (a, b) = (
            generate_mixing_graph(&plain)?,
            generate_mixing_graph(&clustered)?,
        );
        let degrees = |edges: &[(usize, usize)]| {
            let mut d = vec![0; n];
            for &(u, v) in edges {
                d[u] += 1;
                d[v] += 1;
            }
            d
        };
        assert_eq!(degrees(&a.edges), degrees(&b.edges), "same degrees");
        let (before, after) = (
            a.clustering.transitivity.ok_or("before")?,
            b.clustering.transitivity.ok_or("after")?,
        );
        assert!(before < 0.1, "random ties close few triangles: {before}");
        assert!((after - 0.3).abs() < 0.03, "target 0.3, got {after}");
        let (wa, wb) = (
            a.mixing["milieu"].within.ok_or("within")?,
            b.mixing["milieu"].within.ok_or("within")?,
        );
        assert!((wa - wb).abs() <= MIX_SLACK, "mixing kept: {wa} then {wb}");
        Ok(())
    }

    #[test]
    fn directed_ties_follow_popularity_and_mixing() -> Result {
        let n = 1000;
        let request = MixingRequest {
            nodes: n,
            seed: Some(3),
            attributes: milieu(n),
            mean_degree: Some(6.0),
            directed: true,
            popularity_spread: 1.5,
            mixing: BTreeMap::from([("milieu".to_string(), within_target(0.7))]),
            ..MixingRequest::default()
        };
        let graph = generate_mixing_graph(&request)?;
        let mut seen = HashSet::new();
        let mut out_degree = vec![0usize; n];
        let mut in_degree = vec![0usize; n];
        for &(from, to) in &graph.edges {
            assert_ne!(from, to);
            assert!(seen.insert((from, to)), "no tie twice");
            out_degree[from] += 1;
            in_degree[to] += 1;
        }
        assert!(out_degree.iter().all(|&d| d == 6), "everyone follows six");
        let top = in_degree.iter().max().copied().unwrap_or(0);
        assert!(top > 8 * 6, "a heavy tail of followers: top {top}");
        let within = graph.mixing["milieu"].within.ok_or("within")?;
        assert!((within - 0.7).abs() < 0.03, "target 0.7, got {within}");
        assert!(graph.directed && graph.clustering.transitivity.is_none());
        Ok(())
    }

    #[test]
    fn strengths_are_higher_between_alike() -> Result {
        let n = 300;
        let request = MixingRequest {
            nodes: n,
            seed: Some(4),
            attributes: milieu(n),
            mean_degree: Some(5.0),
            strength: Some(StrengthSpec {
                mean: 0.4,
                spread: 0.5,
                same: BTreeMap::from([("milieu".to_string(), 1.5)]),
            }),
            ..MixingRequest::default()
        };
        let graph = generate_mixing_graph(&request)?;
        let strengths = graph.strengths.ok_or("strengths")?;
        assert_eq!(strengths.len(), graph.edges.len());
        assert!(strengths.iter().all(|&s| s > 0.0 && s < 1.0));
        let mean = |alike: bool| {
            let xs: Vec<f64> = graph
                .edges
                .iter()
                .zip(&strengths)
                .filter(|((a, b), _)| (a % 3 == b % 3) == alike)
                .map(|(_, &s)| s)
                .collect();
            xs.iter().sum::<f64>() / to_f64(xs.len())
        };
        let (alike, apart) = (mean(true), mean(false));
        assert!(
            (apart - 0.4).abs() < 0.05,
            "typical strength 0.4, got {apart}"
        );
        assert!(alike > apart + 0.2, "alike {alike}, apart {apart}");
        Ok(())
    }

    #[test]
    fn bad_requests_are_refused() {
        let unknown = MixingRequest {
            nodes: 2,
            mean_degree: Some(1.0),
            mixing: BTreeMap::from([(
                "sex".to_string(),
                MixingTarget {
                    within: Some(0.5),
                    matrix: None,
                },
            )]),
            ..MixingRequest::default()
        };
        assert!(generate_mixing_graph(&unknown).is_err());
        let no_degree = MixingRequest {
            nodes: 2,
            ..MixingRequest::default()
        };
        assert!(generate_mixing_graph(&no_degree).is_err());
        let clustered_directed = MixingRequest {
            nodes: 2,
            mean_degree: Some(1.0),
            directed: true,
            clustering: Some(0.2),
            ..MixingRequest::default()
        };
        assert!(generate_mixing_graph(&clustered_directed).is_err());
        let full_strength = MixingRequest {
            nodes: 2,
            mean_degree: Some(1.0),
            strength: Some(StrengthSpec {
                mean: 1.0,
                ..StrengthSpec::default()
            }),
            ..MixingRequest::default()
        };
        assert!(generate_mixing_graph(&full_strength).is_err());
    }

    #[test]
    fn directed_high_degree_hits_exact_out_degree_and_scales_to_5000_nodes() -> Result {
        // Dense directed request where sorted-pending_zero update used to drop edges.
        let dense = MixingRequest {
            nodes: 20,
            seed: Some(11),
            attributes: milieu(20),
            degrees: Some(vec![15; 20]),
            directed: true,
            popularity_spread: 1.0,
            mixing: BTreeMap::from([("milieu".to_string(), within_target(0.6))]),
            ..MixingRequest::default()
        };
        let g = generate_mixing_graph(&dense)?;
        assert_eq!(g.edges.len(), 300, "exact 20 * 15 directed arcs");

        // Block-aggregated IPF scales cleanly to N = 5000 without O(N^2) blowup.
        let large = MixingRequest {
            nodes: 5000,
            seed: Some(7),
            attributes: milieu(5000),
            mean_degree: Some(4.0),
            directed: true,
            popularity_spread: 1.2,
            mixing: BTreeMap::from([("milieu".to_string(), within_target(0.7))]),
            ..MixingRequest::default()
        };
        let gl = generate_mixing_graph(&large)?;
        assert_eq!(gl.edges.len(), 20_000);
        let within = gl.mixing["milieu"].within.ok_or("within")?;
        assert!((within - 0.7).abs() < 0.03, "got within={within}");
        Ok(())
    }

    #[test]
    fn directed_own_block_sampling_is_unbiased_for_equal_and_hub_popularities() {
        // Two 2-node blocks with uniform factors [1, 1]; node 0's 3 valid targets
        // {1, 2, 3} all have popularity 1.0, so exact P(target == 1) == 1/3 even
        // when node 0 itself is a high-popularity hub (popularity[0] == 9.0).
        for pop0 in [1.0_f64, 9.0_f64] {
            let popularity = [pop0, 1.0, 1.0, 1.0];
            let cells = vec![
                DirectedGroupBlock {
                    block_id: 0,
                    members: vec![0, 1],
                    pop_sum: pop0 + 1.0,
                    member_dist: WeightedIndex::new([pop0, 1.0]).ok(),
                },
                DirectedGroupBlock {
                    block_id: 1,
                    members: vec![2, 3],
                    pop_sum: 2.0,
                    member_dist: WeightedIndex::new([1.0, 1.0]).ok(),
                },
            ];
            let factors = [1.0, 1.0];
            let mut block_weights = Vec::new();
            let mut picked = HashSet::new();
            let mut edges = Vec::new();
            let mut rng = seeded_rng(Some(42));
            let trials = 6_000usize;
            let mut own_hits = 0usize;
            for _ in 0..trials {
                edges.clear();
                sample_directed_for_node(
                    0,
                    0,
                    1,
                    3,
                    &cells,
                    &factors,
                    &popularity,
                    &mut block_weights,
                    &mut picked,
                    &mut edges,
                    &mut rng,
                );
                assert_eq!(edges.len(), 1);
                if edges[0].1 == 1 {
                    own_hits += 1;
                }
            }
            let p_own = to_f64(own_hits) / to_f64(trials);
            assert!(
                (p_own - 1.0 / 3.0).abs() < 0.025,
                "pop0={pop0}: own-block probability {p_own} drifted from exact 1/3"
            );
        }
    }
}
