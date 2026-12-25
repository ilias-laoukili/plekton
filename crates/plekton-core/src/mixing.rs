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
//! degrees still wanted, only where the targets allow ties. When the nodes
//! left cannot tie with each other, a third pass splits a tie `x-y` into `u-x`
//! and `v-y`. A clustering target then rewires pairs of ties to close
//! triangles, keeping every degree and the mixing.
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
    count_to_f64 as to_f64,
    mixing::attribute_mixing,
    skipped::SkippedMetric,
    stop,
    transitivity::{transitivity, TRANSITIVITY_THRESHOLD},
};
use rand::{distributions::WeightedIndex, seq::SliceRandom, Rng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, LogNormal, Normal};
use serde::{Deserialize, Serialize};

use crate::{
    sampling::{check_size, check_stop, seeded_rng},
    SynthGraphError,
};

/// Maximum `n_blocks × n_blocks` entries allowed in undirected IPF tables
/// (~128 MB per matrix), matching `plekton-fit`'s quadratic budget.
const MAX_MIXING_BLOCKS_SQ: usize = 16_000_000;

/// Rounds of iterative proportional fitting.
const FIT_ROUNDS: usize = 30;
/// Attempts to place one tie before giving it up.
const PLACE_TRIES: usize = 20;
/// Ties looked at in order, and as many at random, to finish two missing degrees: few for every
/// pair of nodes, then many for the pairs that are left.
const SPLIT_TRIES: [usize; 2] = [50, 500];
/// Looks per tie of a group, on top of 10 000, before its missing degrees are given up.
const SPLIT_LOOKS: usize = 10;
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
    /// A pair left out has share 0. A category that no node has is refused,
    /// unless all its shares are 0.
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
    /// Wanted degree of every node, cut to `max_degree` and to the other nodes
    /// of its group. Replaces `mean_degree`.
    #[serde(default)]
    pub degrees: Option<Vec<usize>>,
    /// Mean wanted degree of the nodes that have someone to tie with, used when
    /// `degrees` is not given. Refused above what the groups and `max_degree`
    /// allow.
    #[serde(default)]
    pub mean_degree: Option<f64>,
    /// Spread of wanted degrees around `mean_degree` (σ of a log-normal);
    /// `0` gives everyone the same degree, or nearly when the mean is not whole
    /// or a group would add up to an odd number.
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
    /// Measured transitivity (`None` for a directed graph, without a path of
    /// two ties, or above 20 000 nodes, where
    /// [`MixingGraph::metrics_skipped`] says so).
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
    /// Mean degree asked for (out-degree when directed): `mean_degree`, or the
    /// mean of `degrees` over the nodes given more than 0, once cut to
    /// `max_degree` and to their group. `None` when no node can take a tie — no
    /// node at all, nobody to tie with, or every entry of `degrees` 0 — so the
    /// mean would be over nothing.
    pub wanted_degree: Option<f64>,
    /// Mean degree reached by the same nodes (with `mean_degree`, those that
    /// have someone to tie with); `None` exactly when [`Self::wanted_degree`]
    /// is.
    pub mean_degree: Option<f64>,
    /// Nodes in a group whose degree (out-degree when directed) stays below
    /// the one asked for.
    pub unmet_degrees: usize,
    /// Mixing of every attribute given, targeted or not.
    pub mixing: BTreeMap<String, AttributeReport>,
    /// Clustering, target and measured.
    pub clustering: ClusteringReport,
    /// Why [`Self::wanted_degree`] and [`Self::mean_degree`], or the
    /// transitivity above 20 000 nodes, are `None`, when they are.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub metrics_skipped: Vec<SkippedMetric>,
}

/// Generates a graph from a [`MixingRequest`].
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] when a per-node list has the
/// wrong length, a target names an attribute that is not given, a `within`
/// is outside `[0, 1]`, a target has both or neither of `within` and
/// `matrix`, a `matrix` gives ties to a category no node has, neither
/// `degrees` nor `mean_degree` is given, `mean_degree` is above what the
/// groups and `max_degree` allow, a clustering target is outside `[0, 1]` or
/// given for a directed graph, or a strength is malformed.
pub fn generate_mixing_graph(request: &MixingRequest) -> Result<MixingGraph, SynthGraphError> {
    check_size("nodes", request.nodes)?;
    validate(request)?;
    let n = request.nodes;
    let mut rng = seeded_rng(request.seed);

    let codes = category_codes(request);
    check_categories(request, &codes)?;

    let groups = group_ids(request);
    let limits = degree_limits(request, &groups);
    let (wanted, leaving) = wanted_degrees(request, &limits, &groups, &mut rng)?;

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
                close_triangles(edges, n, target, &labels, &mut rng)?
            }
            None => edges,
        }
    };
    let strengths = match &request.strength {
        Some(spec) => Some(tie_strengths(spec, &edges, &codes, &mut rng)?),
        None => None,
    };

    // `mean_degree` is about the nodes that have someone to tie with, `degrees` about the
    // nodes given more than 0.
    let asked_mean = request.mean_degree.filter(|_| request.degrees.is_none());
    let able = asked_mean.map_or(&wanted, |_| &limits);
    let reaching: Vec<usize> = (0..n).filter(|&u| able[u] > 0).collect();
    let mut degree = vec![0usize; n];
    for &(a, b) in &edges {
        degree[a] += 1;
        if !request.directed {
            degree[b] += 1;
        }
    }
    let unmet_degrees = unmet_degrees(request, &groups, &wanted, &leaving, &degree);
    // A mean over the nodes that can take ties: none when there are none.
    let mean = |xs: &[usize]| {
        (!reaching.is_empty())
            .then(|| to_f64(reaching.iter().map(|&u| xs[u]).sum()) / to_f64(reaching.len()))
    };
    let mut metrics_skipped = if reaching.is_empty() {
        let because = "no node can take a tie, so there is no node to average over";
        vec![
            SkippedMetric::undefined("wanted_degree", because),
            SkippedMetric::undefined("mean_degree", because),
        ]
    } else {
        Vec::new()
    };
    if !request.directed && n > TRANSITIVITY_THRESHOLD {
        metrics_skipped.push(SkippedMetric::too_large(
            "transitivity",
            n,
            TRANSITIVITY_THRESHOLD,
        ));
    }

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
        wanted_degree: mean(&wanted).map(|m| asked_mean.unwrap_or(m)),
        mean_degree: mean(&degree),
        unmet_degrees,
        directed: request.directed,
        edges,
        strengths,
        mixing,
        clustering,
        metrics_skipped,
    })
}

/// Category names and the category index of every node, per attribute.
fn category_codes(request: &MixingRequest) -> Codes<'_> {
    let mut codes = Codes::new();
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
    codes
}

/// Refuses a `matrix` that gives ties to a category no node has.
fn check_categories(request: &MixingRequest, codes: &Codes<'_>) -> Result<(), SynthGraphError> {
    for (name, target) in &request.mixing {
        let names = &codes[name.as_str()].0;
        for (u, row) in target.matrix.iter().flatten() {
            for (v, _) in row.iter().filter(|(_, &share)| share > 0.0) {
                if let Some(absent) = [u, v].into_iter().find(|c| names.binary_search(c).is_err()) {
                    let known = names[..names.len().min(10)].join(", ");
                    let more = if names.len() > 10 { " and others" } else { "" };
                    return Err(SynthGraphError::InvalidParameter(format!(
                        "'{name}': the matrix gives ties to category '{absent}', which no node has (the nodes have: {known}{more})"
                    )));
                }
            }
        }
    }
    Ok(())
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

    let expected = fit(&stubs, &labels, &targets)?;
    // Budgets far from the degrees mean that the targets contradict them: both cannot be met.
    let ends = expected.iter().map(|row| row.iter().sum::<f64>());
    let off: f64 = ends
        .zip(&stubs)
        .map(|(ends, asked)| (ends - asked).abs())
        .sum();
    let agree = off <= 0.05 * total;
    place(&expected, agree, &members, &block_of, wanted, groups, rng)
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

/// Most ties each node can take: the other nodes of its group, at most `max_degree`.
fn degree_limits(request: &MixingRequest, groups: &[Option<usize>]) -> Vec<usize> {
    let mut sizes: HashMap<usize, usize> = HashMap::new();
    for g in groups.iter().flatten() {
        *sizes.entry(*g).or_insert(0) += 1;
    }
    let cap = request.max_degree.unwrap_or(usize::MAX);
    groups
        .iter()
        .map(|g| g.map_or(0, |g| (sizes[&g] - 1).min(cap)))
        .collect()
}

/// Wanted degree of every node, never above its limit: `degrees`, or drawn so that the nodes
/// that can take a tie average `mean_degree` as closely as whole degrees allow. The second part
/// is what [`even_groups`] returns.
fn wanted_degrees(
    request: &MixingRequest,
    limits: &[usize],
    groups: &[Option<usize>],
    rng: &mut ChaCha8Rng,
) -> Result<(Vec<usize>, Vec<Vec<usize>>), SynthGraphError> {
    if let Some(degrees) = &request.degrees {
        let cut = degrees.iter().zip(limits).map(|(&d, &limit)| d.min(limit));
        return Ok((cut.collect(), Vec::new()));
    }
    let mean = request.mean_degree.unwrap_or(0.0);
    let able = to_f64(limits.iter().filter(|&&limit| limit > 0).count());
    if able <= 0.0 || mean <= 0.0 {
        return Ok((vec![0; limits.len()], Vec::new()));
    }
    let room: f64 = limits.iter().map(|&limit| to_f64(limit)).sum();
    if mean > room / able * (1.0 + 1e-9) {
        return Err(SynthGraphError::InvalidParameter(format!(
            "mean_degree {mean} is above {}, the limit set by the groups and max_degree: a node ties at most once with each other node of its group, and at most max_degree times",
            room / able
        )));
    }
    let spread = LogNormal::new(0.0, request.degree_spread)
        .map_err(|e| SynthGraphError::InvalidParameter(e.to_string()))?;
    let weights: Vec<f64> = limits.iter().map(|_| spread.sample(rng)).collect();
    let weight: f64 = weights.iter().sum();
    if !weight.is_finite() || weight <= 0.0 {
        return Err(SynthGraphError::InvalidParameter(
            "degree_spread produced non-finite log-normal weights".into(),
        ));
    }
    let total = (mean * able).min(room);
    let shares = capped_shares(&weights, limits, total);
    let mut degrees: Vec<usize> = shares.iter().map(|share| whole(share.floor())).collect();
    // An undirected tie has two ends, so the degrees must add up to an even number.
    let ends = if request.directed { 1 } else { 2 };
    let goal = ends * whole((total / to_f64(ends)).round());
    let missing = goal.saturating_sub(degrees.iter().sum());
    if missing > 0 {
        // The largest remainders first, at random among equals: a fixed order would line up
        // with attributes that follow the node ids.
        let mut order: Vec<usize> = (0..limits.len())
            .filter(|&u| degrees[u] < limits[u])
            .collect();
        order.shuffle(rng);
        order.sort_by(|&a, &b| shares[b].fract().total_cmp(&shares[a].fract()));
        for &u in order.iter().take(missing) {
            degrees[u] += 1;
        }
    }
    let leaving = if request.directed {
        Vec::new()
    } else {
        even_groups(&mut degrees, limits, groups, rng)
    };
    Ok((degrees, leaving))
}

/// Shares `total` in proportion to `weights`, no share above its limit: what a node cannot
/// take goes to the others.
fn capped_shares(weights: &[f64], limits: &[usize], total: f64) -> Vec<f64> {
    let mut full: Vec<bool> = limits.iter().map(|&limit| limit == 0).collect();
    loop {
        let (mut rest, mut weight) = (total, 0.0);
        for ((&w, &limit), &full) in weights.iter().zip(limits).zip(&full) {
            if full {
                rest -= to_f64(limit);
            } else {
                weight += w;
            }
        }
        let scale = rest / weight;
        let mut more = false;
        for ((&w, &limit), full) in weights.iter().zip(limits).zip(&mut full) {
            if !*full && scale * w >= to_f64(limit) {
                *full = true;
                more = true;
            }
        }
        if !more {
            return weights
                .iter()
                .zip(limits)
                .zip(&full)
                .map(|((&w, &limit), &full)| if full { to_f64(limit) } else { scale * w })
                .collect();
        }
    }
}

/// Ties stay inside a group: when its degrees add up to an odd number, one node is left without a
/// partner. Half of these groups take one more end each, so that the total stays the same, and the
/// others are returned. An odd group with no free place cannot take one: groups with two free
/// places take two instead.
///
/// Ends go to the lowest degrees of a group: anything else could turn degrees that a graph can
/// have, such as 1, 0, 0, into 2, 0, 0. Who is left without a partner is up to the placing, which
/// knows whom the targets let each node tie with.
fn even_groups(
    degrees: &mut [usize],
    limits: &[usize],
    groups: &[Option<usize>],
    rng: &mut ChaCha8Rng,
) -> Vec<Vec<usize>> {
    let mut members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (u, g) in groups.iter().enumerate() {
        if let Some(g) = *g {
            members.entry(g).or_default().push(u);
        }
    }
    let (mut odd, mut even): (Vec<Vec<usize>>, Vec<Vec<usize>>) = members
        .into_values()
        .partition(|nodes| nodes.iter().map(|&u| degrees[u]).sum::<usize>() % 2 == 1);
    // The free places of a group, lowest degree first, at random among equals.
    let free = |nodes: &[usize], degrees: &[usize], rng: &mut ChaCha8Rng| {
        let mut free: Vec<usize> = nodes.to_vec();
        free.retain(|&u| degrees[u] < limits[u]);
        free.shuffle(rng);
        free.sort_by_key(|&u| degrees[u]);
        free
    };
    odd.shuffle(rng);
    let mut left = odd.len();
    let mut leaving = Vec::new();
    for nodes in odd {
        match free(&nodes, degrees, rng).first() {
            Some(&u) if left > 0 => {
                degrees[u] += 1;
                left -= 2;
                even.push(nodes);
            }
            _ => leaving.push(nodes),
        }
    }
    if left > 0 {
        even.shuffle(rng);
        for nodes in &even {
            let free = free(nodes, degrees, rng);
            let taken = free.len().min(left) / 2 * 2;
            for &u in &free[..taken] {
                degrees[u] += 1;
            }
            left -= taken;
        }
    }
    leaving.truncate(leaving.len() - left);
    leaving
}

/// Nodes in a group whose degree stays below the one asked for. Whoever is left without a partner
/// in the groups that [`even_groups`] returns does not count: another group took the tie.
fn unmet_degrees(
    request: &MixingRequest,
    groups: &[Option<usize>],
    wanted: &[usize],
    leaving: &[Vec<usize>],
    degree: &[usize],
) -> usize {
    // `wanted` is already cut to the size of the group: `degrees` says what was asked for.
    let cap = request.max_degree.unwrap_or(usize::MAX);
    let given = request.degrees.as_ref();
    let below = (0..degree.len())
        .filter(|&u| groups[u].is_some())
        .filter(|&u| degree[u] < given.map_or(wanted[u], |degrees| degrees[u].min(cap)))
        .count();
    let alone = |nodes: &&Vec<usize>| nodes.iter().any(|&u| degree[u] + 1 == wanted[u]);
    below - leaving.iter().filter(alone).count()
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
                "a mixing matrix has no share above 0".into(),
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
                "a mixing matrix has no share above 0".into(),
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
    let apart = across(shares)?;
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
fn across(shares: &[f64]) -> Result<Vec<Vec<f64>>, SynthGraphError> {
    let c = shares.len();
    let mut m: Vec<Vec<f64>> = (0..c)
        .map(|u| {
            (0..c)
                .map(|v| if u == v { 0.0 } else { shares[u] * shares[v] })
                .collect()
        })
        .collect();
    let stop = stop::flag();
    for _ in 0..200 {
        check_stop(&stop)?;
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
    Ok(m)
}

/// Expected tie ends between blocks: keeps each block's stubs and comes as
/// close as it can to every attribute's target at once.
fn fit(
    stubs: &[f64],
    labels: &[Vec<usize>],
    targets: &[Vec<Vec<f64>>],
) -> Result<Vec<Vec<f64>>, SynthGraphError> {
    let k = stubs.len();
    let total: f64 = stubs.iter().sum();
    if total <= 0.0 {
        return Ok(vec![vec![0.0; k]; k]);
    }
    let mut e: Vec<Vec<f64>> = (0..k)
        .map(|i| (0..k).map(|j| stubs[i] * stubs[j] / total).collect())
        .collect();
    let stop = stop::flag();
    for _ in 0..FIT_ROUNDS {
        for (a, t) in targets.iter().enumerate() {
            check_stop(&stop)?;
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
    Ok(e)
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

/// Places the ties in three passes, only between nodes of the same group and
/// never beyond a node's wanted degree.
///
/// 1. Budgets: about `expected[i][j]` ties between blocks `i` and `j`.
/// 2. Filling: degrees still wanted (a household rarely holds exactly the mix
///    the budgets assume) are filled between block pairs the targets allow
///    (`expected > 0`, so a `within = 0` stays exact), preferring the pairs
///    still furthest below their budget.
/// 3. Finishing: see [`finish_degrees`].
fn place(
    expected: &[Vec<f64>],
    agree: bool,
    members: &[Vec<usize>],
    block_of: &[usize],
    wanted: &[usize],
    groups: &[Option<usize>],
    rng: &mut ChaCha8Rng,
) -> Result<Vec<(usize, usize)>, SynthGraphError> {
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
    let stop = stop::flag();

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
            check_stop(&stop)?;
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
            check_stop(&stop)?;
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

    // 3. Finishing.
    let unfinished = unfinished_groups(wanted, groups, &degree);
    if !unfinished.is_empty() {
        finish_degrees(
            budget,
            agree,
            block_of,
            wanted,
            groups,
            unfinished,
            &mut degree,
            &mut ties,
            &mut placed,
            rng,
        )?;
    }

    let mut edges: Vec<(usize, usize)> = ties.into_iter().collect();
    edges.sort_unstable();
    Ok(edges)
}

/// The nodes of one group below their wanted degree, and the ties of that group.
type Unfinished = (Vec<usize>, Vec<(usize, usize)>);

/// The groups with at least two tie ends missing (one alone has nobody to tie with), without
/// their ties.
fn unfinished_groups(
    wanted: &[usize],
    groups: &[Option<usize>],
    degree: &[usize],
) -> BTreeMap<usize, Unfinished> {
    let mut unfinished: BTreeMap<usize, Unfinished> = BTreeMap::new();
    for (u, group) in groups.iter().enumerate() {
        if let (Some(g), true) = (*group, degree[u] < wanted[u]) {
            unfinished.entry(g).or_default().0.push(u);
        }
    }
    unfinished
        .retain(|_, (short, _)| short.iter().map(|&u| wanted[u] - degree[u]).sum::<usize>() > 1);
    unfinished
}

/// Finishes the degrees still missing when the short nodes cannot tie with each other: a tie
/// `x-y` becomes `u-x` and `v-y`, where `u` and `v` are short, or are one node short of two.
///
/// `x` and `y` keep their degree, ties stay inside their group, and only blocks with a `budget`
/// are tied. The first split that follows the budgets is taken, else the best of those looked at:
/// degrees come before shares, so in small groups a share can still move away from its target.
/// When the targets contradict the degrees (they do not `agree`), no split takes a tie from a pair
/// of blocks below its budget: the shares are kept, and degrees stay missing.
/// Draws nothing when no degree is missing.
#[allow(
    clippy::too_many_arguments,
    reason = "the state of `place`, which calls it once"
)]
fn finish_degrees(
    budget: impl Fn(usize, usize) -> f64,
    agree: bool,
    block_of: &[usize],
    wanted: &[usize],
    groups: &[Option<usize>],
    mut unfinished: BTreeMap<usize, Unfinished>,
    degree: &mut [usize],
    ties: &mut HashSet<(usize, usize)>,
    placed: &mut [Vec<f64>],
    rng: &mut ChaCha8Rng,
) -> Result<(), SynthGraphError> {
    let cell = |a: usize, b: usize| pair(block_of[a], block_of[b]);
    let allowed = |a: usize, b: usize| {
        let (row, col) = cell(a, b);
        budget(row, col) > 0.0
    };
    for &(a, b) in ties.iter() {
        if let Some((_, own)) = groups[a].and_then(|g| unfinished.get_mut(&g)) {
            own.push((a, b));
        }
    }

    let stop = stop::flag();
    for (mut short, mut own) in unfinished.into_values() {
        // By block: two short nodes of one block can most often split a tie of that block.
        short.sort_by_key(|&u| block_of[u]);
        own.sort_unstable_by_key(|&(a, b)| (block_of[a], a, b));
        let first_tie: Vec<usize> = short
            .iter()
            .map(|&u| own.partition_point(|&(a, _)| block_of[a] < block_of[u]))
            .collect();
        let mut left = SPLIT_LOOKS * own.len() + 10_000;
        for tries in SPLIT_TRIES {
            // Pairs of blocks for which the targets forbid every tie looked at in this pass:
            // looking again for each pair of their nodes would only cost time.
            let mut hopeless: HashSet<(usize, usize)> = HashSet::new();
            // Every pair of short nodes, the nearest in block order first; `u == v` at gap 0.
            let pairs =
                (0..short.len()).flat_map(|gap| (0..short.len() - gap).map(move |i| (i, i + gap)));
            for (i, j) in pairs {
                check_stop(&stop)?;
                let (u, v) = (short[i], short[j]);
                let blocks = (block_of[u], block_of[v]);
                while degree[u] + usize::from(u == v) < wanted[u]
                    && degree[v] < wanted[v]
                    && !hopeless.contains(&blocks)
                {
                    let mut forbidden = true;
                    let free = |a: usize, b: usize| a != b && !ties.contains(&pair(a, b));
                    let room = |a: usize, b: usize| {
                        let (row, col) = cell(a, b);
                        budget(row, col) - placed[row][col]
                    };
                    let mut best: Option<(f64, usize, usize, usize)> = None;
                    for look in 0..left.min(2 * tries.min(own.len())) {
                        left -= 1;
                        let at = if look % 2 == 0 {
                            (first_tie[i] + look / 2) % own.len()
                        } else {
                            rng.gen_range(0..own.len())
                        };
                        let (a, b) = own[at];
                        for (x, y) in [(a, b), (b, a)] {
                            let kept = agree
                                || room(x, y) < 0.0
                                || [cell(u, x), cell(v, y)].contains(&cell(x, y));
                            if !(kept && allowed(u, x) && allowed(v, y)) {
                                continue;
                            }
                            forbidden = false;
                            let gain = room(u, x) + room(v, y) - room(x, y);
                            if best.is_none_or(|(most, ..)| gain > most) && free(u, x) && free(v, y)
                            {
                                best = Some((gain, at, x, y));
                            }
                        }
                        if best.is_some_and(|(gain, ..)| gain > 0.0) {
                            break;
                        }
                    }
                    let Some((_, at, x, y)) = best else {
                        if forbidden {
                            hopeless.insert(blocks);
                        }
                        break;
                    };
                    for ((row, col), change) in
                        [(cell(x, y), -1.0), (cell(u, x), 1.0), (cell(v, y), 1.0)]
                    {
                        placed[row][col] += change;
                    }
                    ties.remove(&own[at]);
                    own[at] = pair(u, x);
                    own.push(pair(v, y));
                    ties.extend([pair(u, x), pair(v, y)]);
                    degree[u] += 1;
                    degree[v] += 1;
                }
                left = left.saturating_sub(1);
                if left == 0 {
                    break;
                }
            }
        }
    }
    Ok(())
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
/// what they were. Fails once the stop flag of this thread is raised.
fn close_triangles(
    edges: Vec<(usize, usize)>,
    nodes: usize,
    target: f64,
    labels: &[&[usize]],
    rng: &mut ChaCha8Rng,
) -> Result<Vec<(usize, usize)>, SynthGraphError> {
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
    let stop = stop::flag();
    // On a dense graph this first count alone takes a minute.
    let mut triangles = 0;
    for &(a, b) in &edges {
        check_stop(&stop)?;
        triangles += common(&adjacent, &ties, a, b);
    }
    triangles /= 3;
    let hubs: Vec<usize> = (0..nodes).filter(|&h| adjacent[h].len() >= 2).collect();
    if hubs.is_empty() {
        return Ok(edges);
    }
    // Change, per attribute, in the count of ties of each pair of categories.
    let mut moved: Vec<HashMap<(usize, usize), i64>> = vec![HashMap::new(); labels.len()];
    let mut distance = vec![0i64; labels.len()];
    let mut new_distance = vec![0i64; labels.len()];
    let slack = MIX_SLACK * to_f64(edges.len());

    for _ in 0..REWIRE_TRIES * edges.len() {
        check_stop(&stop)?;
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
    Ok(edges)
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
    /// Weight factor per pair of categories, follower first. A `within` target needs two at
    /// most, in one row: inside a category, then across.
    factors: Vec<Vec<f64>>,
}

impl Follow<'_> {
    /// Row and column of a pair of categories, follower first, in [`Self::factors`].
    fn entry(&self, u: usize, v: usize) -> (usize, usize) {
        if self.goal.is_some() {
            (u, v)
        } else {
            (0, usize::from(u != v))
        }
    }

    /// One round of fitting, given the expected ties `now`, laid out like the factors.
    fn refit(&mut self, now: &[Vec<f64>]) {
        let total: f64 = now.iter().flatten().sum();
        if total <= 0.0 {
            return;
        }
        if let Some(goal) = &self.goal {
            let c = self.factors.len();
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
            let share = now[0][0] / total;
            let ratios = [w / share, (1.0 - w) / (1.0 - share)];
            for (f, ratio) in self.factors[0].iter_mut().zip(ratios) {
                // Not finite when no tie is expected on that side: nothing to rescale.
                if ratio.is_finite() {
                    *f *= ratio;
                }
            }
        }
        // Each row is divided by its largest finite factor. Only the ratios inside a row
        // matter: a follower compares its own targets. On one scale for the whole table, a row
        // whose share is far from its out-degrees would shrink to 0 within the 30 rounds.
        for row in &mut self.factors {
            let max_f = row
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(0.0_f64, f64::max);
            for f in row {
                if !f.is_finite() {
                    *f = 1.0;
                } else if *f > 0.0 {
                    // A target out of reach shrinks a factor at every round. The floor keeps the
                    // product over several attributes above 0: only a target of 0 forbids a tie.
                    *f = (*f / max_f).max(1e-30);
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
            "a mixing matrix has no share above 0".into(),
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
            "a mixing matrix has no share above 0".into(),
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
        let factors = if goal.is_some() {
            vec![vec![1.0; c]; c]
        } else {
            vec![vec![1.0; c.min(2)]]
        };
        targeted.push(Follow {
            labels: per_node,
            within: target.within,
            goal,
            factors,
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
    /// Members that can be followed (popularity above 0), least popular first: in this order
    /// the differences of `below` stay exact when a few hubs hold nearly all the popularity.
    ranked: Vec<usize>,
    /// Popularity of the first `i` ranked members together, for every `i`.
    below: Vec<f64>,
}

impl DirectedGroupBlock {
    fn new(block_id: usize, members: Vec<usize>, popularity: &[f64]) -> Self {
        let mut ranked: Vec<usize> = members
            .iter()
            .copied()
            .filter(|&v| popularity[v] > 0.0)
            .collect();
        ranked.sort_unstable_by(|&a, &b| popularity[a].total_cmp(&popularity[b]).then(a.cmp(&b)));
        let mut below = vec![0.0];
        let mut sum = 0.0;
        for &v in &ranked {
            sum += popularity[v];
            below.push(sum);
        }
        Self {
            block_id,
            pop_sum: members.iter().map(|&v| popularity[v]).sum(),
            member_dist: WeightedIndex::new(members.iter().map(|&v| popularity[v])).ok(),
            members,
            ranked,
            below,
        }
    }

    /// Place of `v` among the ranked members.
    fn rank(&self, v: usize, popularity: &[f64]) -> usize {
        self.ranked.partition_point(|&w| {
            popularity[w]
                .total_cmp(&popularity[v])
                .then(w.cmp(&v))
                .is_lt()
        })
    }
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
            cells.push(DirectedGroupBlock::new(block_id, members, popularity));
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
        let (i, j) = t.entry(block_labels[src_block][a], block_labels[dst_block][a]);
        w * t.factors[i][j]
    })
}

fn fit_directed_ipf(
    group_blocks: &[Vec<DirectedGroupBlock>],
    block_labels: &[Vec<usize>],
    popularity: &[f64],
    wanted: &[usize],
    targeted: &mut [Follow<'_>],
) -> Result<(), SynthGraphError> {
    // With one `within` target, the categories a follower is not in all have the same factor
    // and count as one: a round costs the number of cells, not its square.
    let one_within = matches!(targeted, [t] if t.within.is_some());
    // Block and popularity of every cell of a group.
    let mut every: Vec<(usize, f64)> = Vec::new();
    let mut dst_w: Vec<f64> = Vec::new();
    let stop = stop::flag();
    for _ in 0..if targeted.is_empty() { 0 } else { FIT_ROUNDS } {
        let mut now: Vec<Vec<Vec<f64>>> = targeted
            .iter()
            .map(|t| vec![vec![0.0; t.factors[0].len()]; t.factors.len()])
            .collect();
        for cells in group_blocks {
            every.clear();
            every.extend(cells.iter().map(|cell| (cell.block_id, cell.pop_sum)));
            let pop_all: f64 = every.iter().map(|cell| cell.1).sum();
            for (si, src_cell) in cells.iter().enumerate() {
                check_stop(&stop)?;
                // The cells to follow, and the place of `src_cell` among them.
                let merged;
                let (dst_cells, own) = if one_within && cells.len() > 2 {
                    let another = every[usize::from(si == 0)].0;
                    merged = [every[si], (another, pop_all - src_cell.pop_sum)];
                    (merged.as_slice(), 0)
                } else {
                    (every.as_slice(), si)
                };
                dst_w.clear();
                let mut others = 0.0_f64;
                let mut self_f = 0.0_f64;
                for (di, &(dst_block, pop_sum)) in dst_cells.iter().enumerate() {
                    let f = block_factor(targeted, block_labels, src_cell.block_id, dst_block);
                    if di == own {
                        self_f = f;
                    } else {
                        others = f.mul_add(pop_sum, others);
                    }
                    dst_w.push(f * pop_sum);
                }
                let mut scale_sum = 0.0_f64;
                let mut own_ties = 0.0_f64;
                for &u in &src_cell.members {
                    if wanted[u] == 0 {
                        continue;
                    }
                    // Subtracted first: a node alone in its cell must expect exactly no tie there,
                    // or the fit raises the factor of that rounding error until all others are 0.
                    let mates = self_f * (src_cell.pop_sum - popularity[u]);
                    let z_u = mates + others;
                    if z_u > 0.0 {
                        let s = to_f64(wanted[u]) / z_u;
                        scale_sum += s;
                        own_ties = s.mul_add(mates, own_ties);
                    }
                }
                if scale_sum <= 0.0 {
                    continue;
                }
                for (di, &(dst_block, _)) in dst_cells.iter().enumerate() {
                    let contrib = if di == own {
                        own_ties
                    } else {
                        scale_sum * dst_w[di]
                    };
                    if contrib > 0.0 {
                        for (a, mat) in now.iter_mut().enumerate() {
                            let lu = block_labels[src_cell.block_id][a];
                            let lv = block_labels[dst_block][a];
                            let (i, j) = targeted[a].entry(lu, lv);
                            mat[i][j] += contrib;
                        }
                    }
                }
            }
        }
        for (t, now) in targeted.iter_mut().zip(&now) {
            t.refit(now);
        }
    }
    Ok(())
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
    )?;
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

/// Draws the nodes `u` still has to follow, with weight `factor x popularity`.
///
/// The nodes already drawn, and `u` itself, cut the ranked members of the cells into runs of
/// free nodes: a draw takes a run, then a node in it. The cost follows the number of cells and
/// of ties of `u`, not the number of nodes.
#[allow(
    clippy::too_many_arguments,
    reason = "internal exact fallback sampler for dense directed nodes"
)]
fn sample_node_remaining_exact(
    u: usize,
    si: usize,
    want: usize,
    cells: &[DirectedGroupBlock],
    factors: &[f64],
    popularity: &[f64],
    picked: &mut HashMap<usize, usize>,
    edges: &mut Vec<(usize, usize)>,
    rng: &mut ChaCha8Rng,
) {
    let mut taken: Vec<(usize, usize)> = picked
        .iter()
        .map(|(&v, &di)| (di, cells[di].rank(v, popularity)))
        .collect();
    if popularity[u] > 0.0 {
        taken.push((si, cells[si].rank(u, popularity)));
    }
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    while picked.len() < want {
        #[expect(
            clippy::stable_sort_primitive,
            reason = "all but the last draws are in order already, which the stable sort uses"
        )]
        taken.sort();
        // The runs of free ranks: (cell, first rank, end).
        runs.clear();
        let mut next = taken.iter().peekable();
        for (di, cell) in cells.iter().enumerate() {
            let mut start = 0;
            while let Some(&(_, rank)) = next.next_if(|t| t.0 == di) {
                runs.push((di, start, rank));
                start = rank + 1;
            }
            runs.push((di, start, cell.ranked.len()));
        }
        let weights = runs
            .iter()
            .map(|&(di, start, end)| factors[di] * (cells[di].below[end] - cells[di].below[start]));
        let Ok(run_dist) = WeightedIndex::new(weights) else {
            return;
        };
        // A node drawn since the last cut is a miss; after a few, cut the runs again. The first
        // draw after a cut is always a new node.
        let mut misses = 0usize;
        while picked.len() < want && misses < 4 {
            let (di, start, end) = runs[run_dist.sample(rng)];
            let cell = &cells[di];
            let at = rng.gen_range(cell.below[start]..cell.below[end]);
            let rank = start + cell.below[start..end].partition_point(|&b| b <= at) - 1;
            let v = cell.ranked[rank];
            if picked.insert(v, di).is_none() {
                edges.push((u, v));
                taken.push((di, rank));
                misses = 0;
            } else {
                misses += 1;
            }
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
    block_dist: Option<&WeightedIndex<f64>>,
    picked: &mut HashMap<usize, usize>,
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

    let Some(block_dist) = block_dist else {
        return;
    };

    picked.clear();
    let mut misses = 0usize;
    while picked.len() < want {
        let di = block_dist.sample(rng);
        let picked_ok = cells[di].member_dist.as_ref().is_some_and(|member_dist| {
            let v = cells[di].members[member_dist.sample(rng)];
            if v != u && picked.insert(v, di).is_none() {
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
                    u, si, want, cells, factors, popularity, picked, edges, rng,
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
    // The nodes one node follows, with their cell.
    let mut picked: HashMap<usize, usize> = HashMap::new();
    let mut factors: Vec<f64> = Vec::new();
    let stop = stop::flag();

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
                    total_avail_all += dst_cell.ranked.len();
                }
                factors.push(f_clean);
            }
            if total_avail_all == 0 {
                continue;
            }
            // The cell of the follower keeps its full weight: drawing the follower itself is a
            // miss, which leaves the other weights exact. Alone in its cell, it has nobody there.
            let alone = src_cell.members.len() == 1;
            let block_dist = WeightedIndex::new(cells.iter().zip(&factors).enumerate().map(
                |(di, (cell, f))| {
                    if alone && di == si {
                        0.0
                    } else {
                        f * cell.pop_sum
                    }
                },
            ))
            .ok();

            for &u in &src_cell.members {
                check_stop(&stop)?;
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
                        block_dist.as_ref(),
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
            // Rounding would reach the ends of the open interval.
            (1.0 / (1.0 + (-x).exp())).clamp(f64::MIN_POSITIVE, 1.0_f64.next_down())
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
        // No node at all, then nodes that are all given degree 0: the mean
        // degrees are over nothing, so they are absent with their reason, never
        // a made-up 0.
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

    fn matrix_target(shares: &[(&str, &str, f64)]) -> MixingTarget {
        let mut matrix: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
        for &(u, v, share) in shares {
            matrix
                .entry(u.to_string())
                .or_default()
                .insert(v.to_string(), share);
        }
        MixingTarget {
            within: None,
            matrix: Some(matrix),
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

    /// A call can spend nearly all its time in any one of these steps.
    #[test]
    fn a_raised_stop_flag_ends_every_long_step() {
        let rng = &mut seeded_rng(Some(1));
        let (members, blocks, groups) = ([vec![0, 1]], [0; 2], [Some(0); 2]);
        let popularity = [1.0; 2];
        let cells = [vec![DirectedGroupBlock::new(0, vec![0, 1], &popularity)]];
        let mut follow = [Follow {
            labels: &blocks,
            within: Some(1.0),
            goal: None,
            factors: vec![vec![1.0]],
        }];
        stop::set(std::sync::Arc::new(true.into()));
        let ended = [
            across(&[0.5; 2]).is_err(),
            fit(&[2.0], &[vec![0]], &[vec![vec![1.0]]]).is_err(),
            // The budgets, then (none being due there) the filling.
            place(&[vec![2.0]], true, &members, &blocks, &[1; 2], &groups, rng).is_err(),
            place(
                &[vec![1e-9]],
                true,
                &members,
                &blocks,
                &[1; 2],
                &groups,
                rng,
            )
            .is_err(),
            finish_degrees(
                |_, _| 1.0,
                true,
                &blocks,
                &[1; 2],
                &groups,
                unfinished_groups(&[1; 2], &groups, &[0; 2]),
                &mut [0; 2],
                &mut HashSet::new(),
                &mut [vec![0.0]],
                rng,
            )
            .is_err(),
            close_triangles(vec![(0, 1), (1, 2)], 3, 1.0, &[], rng).is_err(),
            fit_directed_ipf(&cells, &[vec![0]], &popularity, &[1; 2], &mut follow).is_err(),
            sample_directed_edges(&cells, &[vec![0]], &popularity, &follow, &[1; 2], 2, rng)
                .is_err(),
        ];
        stop::set(std::sync::Arc::default());
        assert_eq!(ended, [true; 8]);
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
    fn a_tiny_matrix_row_keeps_its_ties() -> Result {
        // The ties of `c` split 1 to 3 however small its shares are. At 1e-12 the graph was empty.
        let n = 3000;
        for tiny in [1e-3, 1e-12, 1e-100] {
            let request = MixingRequest {
                nodes: n,
                seed: Some(1),
                attributes: milieu(n),
                mean_degree: Some(5.0),
                directed: true,
                mixing: BTreeMap::from([(
                    "milieu".to_string(),
                    matrix_target(&[
                        ("a", "a", 0.3),
                        ("a", "b", 0.2),
                        ("a", "c", 0.1),
                        ("b", "a", 0.1),
                        ("b", "b", 0.2),
                        ("b", "c", 0.1),
                        ("c", "a", tiny),
                        ("c", "b", 3.0 * tiny),
                    ]),
                )]),
                ..MixingRequest::default()
            };
            let edges = generate_mixing_graph(&request)?.edges;
            assert_eq!(edges.len(), 5 * n, "row {tiny}");
            let from_c: Vec<usize> = edges
                .iter()
                .filter(|(from, _)| from % 3 == 2)
                .map(|(_, to)| to % 3)
                .collect();
            let to_b = to_f64(from_c.iter().filter(|&&to| to == 1).count()) / to_f64(from_c.len());
            assert!((to_b - 0.75).abs() < 0.03, "row {tiny}: {to_b} go to b");
        }
        Ok(())
    }

    #[test]
    fn strengths_stay_inside_the_open_interval() -> Result {
        for bonus in [40.0, -800.0] {
            let request = MixingRequest {
                nodes: 200,
                seed: Some(1),
                attributes: BTreeMap::from([("c".to_string(), vec!["a".to_string(); 200])]),
                mean_degree: Some(4.0),
                strength: Some(StrengthSpec {
                    mean: 0.5,
                    spread: 0.0,
                    same: BTreeMap::from([("c".to_string(), bonus)]),
                }),
                ..MixingRequest::default()
            };
            let graph = generate_mixing_graph(&request)?;
            let strengths = graph.strengths.ok_or("strengths")?;
            assert!(
                strengths.iter().all(|&s| s > 0.0 && s < 1.0),
                "bonus {bonus}: {}",
                strengths[0]
            );
        }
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

    fn degrees_of(nodes: usize, edges: &[(usize, usize)]) -> Vec<usize> {
        let mut degrees = vec![0; nodes];
        for &(u, v) in edges {
            degrees[u] += 1;
            degrees[v] += 1;
        }
        degrees
    }

    #[test]
    fn wanted_degrees_are_met() -> Result {
        // 200 nodes with degrees 1 to 7: more than half of these graphs missed some.
        for seed in 0..300 {
            let mut rng = seeded_rng(Some(1000 + seed));
            let mut degrees: Vec<usize> = (0..200).map(|_| rng.gen_range(1..=7)).collect();
            if degrees.iter().sum::<usize>() % 2 == 1 {
                degrees[0] = if degrees[0] == 7 { 6 } else { degrees[0] + 1 };
            }
            let graph = generate_mixing_graph(&MixingRequest {
                nodes: 200,
                seed: Some(seed),
                degrees: Some(degrees.clone()),
                ..MixingRequest::default()
            })?;
            assert_eq!(degrees_of(200, &graph.edges), degrees, "seed {seed}");
            assert_eq!(graph.unmet_degrees, 0, "seed {seed}");
        }
        // All ties inside two categories, then a dense graph, then a few very large degrees.
        let base = MixingRequest {
            seed: Some(1),
            ..MixingRequest::default()
        };
        let inside = MixingRequest {
            nodes: 200,
            attributes: BTreeMap::from([(
                "c".to_string(),
                (0..200).map(|i| ["a", "b"][i % 2].to_string()).collect(),
            )]),
            degrees: Some((0..200).map(|i| 1 + i % 7).collect()),
            mixing: BTreeMap::from([("c".to_string(), within_target(1.0))]),
            ..base.clone()
        };
        let dense = MixingRequest {
            nodes: 20,
            degrees: Some(vec![10; 20]),
            ..base.clone()
        };
        let uneven = MixingRequest {
            nodes: 5000,
            mean_degree: Some(10.0),
            degree_spread: 1.5,
            ..base
        };
        for (request, ties) in [(inside, 397), (dense, 100), (uneven, 25_000)] {
            let graph = generate_mixing_graph(&request)?;
            assert_eq!((graph.edges.len(), graph.unmet_degrees), (ties, 0));
            for report in graph.mixing.values() {
                assert_eq!(report.within, Some(1.0));
            }
        }
        Ok(())
    }

    #[test]
    fn degrees_that_cannot_be_met_are_counted() -> Result {
        let request = |degrees: &[usize]| MixingRequest {
            nodes: degrees.len(),
            seed: Some(1),
            degrees: Some(degrees.to_vec()),
            ..MixingRequest::default()
        };
        let only_a = MixingRequest {
            attributes: BTreeMap::from([("c".to_string(), labels(&["a", "a", "b", "b"]))]),
            mixing: BTreeMap::from([("c".to_string(), matrix_target(&[("a", "a", 1.0)]))]),
            ..request(&[1; 4])
        };
        let capped = MixingRequest {
            max_degree: Some(2),
            ..request(&[5; 4])
        };
        let no_group = MixingRequest {
            groups: Some(vec![Some("g".into()), Some("g".into()), None]),
            ..request(&[1; 3])
        };
        for (request, ties, unmet) in [
            (request(&[3; 5]), 7, 1), // an odd sum
            (request(&[5; 4]), 6, 4), // more than the three other nodes
            (only_a, 1, 2),
            (capped, 4, 0),
            (no_group, 1, 0),
        ] {
            let graph = generate_mixing_graph(&request)?;
            assert_eq!((graph.edges.len(), graph.unmet_degrees), (ties, unmet));
        }
        Ok(())
    }

    #[test]
    fn blocks_that_cannot_split_a_tie_are_not_tried_again() -> Result {
        // 40 short nodes in two blocks and 100 ties, none of which the targets allow to split.
        let block_of: Vec<usize> = (0..240).map(|u| u % 2).collect();
        let mut degree: Vec<usize> = (0..240).map(|u| usize::from(u >= 40)).collect();
        let mut ties: HashSet<(usize, usize)> = (20..120).map(|i| (2 * i, 2 * i + 1)).collect();
        let unfinished = unfinished_groups(&[1; 240], &[Some(0); 240], &degree);
        let asked = std::cell::Cell::new(0);
        finish_degrees(
            |_, _| {
                asked.set(asked.get() + 1);
                0.0
            },
            true,
            &block_of,
            &[1; 240],
            &[Some(0); 240],
            unfinished,
            &mut degree,
            &mut ties,
            &mut [vec![0.0; 2], vec![0.0; 2]],
            &mut seeded_rng(Some(1)),
        )?;
        assert_eq!((ties.len(), degree.iter().sum::<usize>()), (100, 200));
        // Three pairs of blocks, 100 then 200 looks, each tie in its two orders. Asking for each
        // of the 780 pairs of nodes would use the whole budget of 11 000 looks.
        assert_eq!(asked.get(), 3 * (100 + 200) * 2);
        Ok(())
    }

    #[test]
    fn shares_that_contradict_the_degrees_are_kept() -> Result {
        // Everyone wants six ties, but the shares give the `b` a twentieth of the tie ends.
        // Finishing the degrees at any price left 0.04 of the ties inside `a`, for 0.9 asked.
        for size in [100, 1000] {
            let graph = generate_mixing_graph(&MixingRequest {
                nodes: 1000,
                seed: Some(1),
                attributes: BTreeMap::from([(
                    "c".to_string(),
                    (0..1000).map(|i| ["a", "b"][i % 2].to_string()).collect(),
                )]),
                groups: Some((0..1000).map(|i| Some(format!("g{}", i / size))).collect()),
                mean_degree: Some(6.0),
                mixing: BTreeMap::from([(
                    "c".to_string(),
                    matrix_target(&[("a", "a", 0.9), ("a", "b", 0.1)]),
                )]),
                ..MixingRequest::default()
            })?;
            let within = graph.mixing["c"].within.ok_or("within")?;
            assert!(within > 0.6, "groups of {size}: {within}");
        }
        Ok(())
    }

    #[test]
    fn small_contradictions_cost_no_ties() -> Result {
        // `b` holds a bit more or less than the 15 % of the ends that this share needs. Some
        // seeds lost a tenth of the ties, and went further from the target.
        let rng = &mut seeded_rng(Some(1));
        let request = MixingRequest {
            nodes: 1200,
            attributes: BTreeMap::from([(
                "c".to_string(),
                (0..1200)
                    .map(|_| ["b", "a"][usize::from(rng.gen::<f64>() < 0.85)].to_string())
                    .collect(),
            )]),
            groups: Some((0..1200).map(|i| Some(format!("h{}", i / 4))).collect()),
            mean_degree: Some(2.0),
            mixing: BTreeMap::from([("c".to_string(), within_target(0.7))]),
            ..MixingRequest::default()
        };
        // Only `a` may tie, so no share can move: 60 nodes and 234 tie ends.
        let only_a = MixingRequest {
            nodes: 120,
            attributes: BTreeMap::from([(
                "c".to_string(),
                (0..120).map(|i| ["a", "b"][i % 2].to_string()).collect(),
            )]),
            degrees: Some((0..120).map(|i| 1 + i / 2 % 7).collect()),
            mixing: BTreeMap::from([("c".to_string(), matrix_target(&[("a", "a", 1.0)]))]),
            ..MixingRequest::default()
        };
        for (request, least) in [(request, 1190), (only_a, 117)] {
            for seed in 0..12 {
                let ties = generate_mixing_graph(&MixingRequest {
                    seed: Some(seed),
                    ..request.clone()
                })?;
                let ties = ties.edges.len();
                assert!(ties >= least, "seed {seed}: {ties} ties, {least} expected");
            }
        }
        Ok(())
    }

    #[test]
    fn small_groups_meet_the_degrees_before_the_shares() -> Result {
        let rng = &mut seeded_rng(Some(2));
        for (names, within, size, mean, ties) in [
            // Households of six with any mix of `a` and `b`: a lone `b` who wants three ties has
            // to tie with three `a`, whatever share of ties the whole graph should have there.
            (vec!["a", "b"], 0.9, 6, 3.0, 1800),
            // No graph has a share so low with four `a` for one `b`, but few degrees are missing.
            (vec!["a", "a", "a", "a", "b"], 0.35, 6, 3.0, 1800),
            // The person left alone in half of the households of three is not one of them.
            (vec!["a", "a", "a", "a", "b"], 0.35, 3, 1.0, 600),
        ] {
            let graph = generate_mixing_graph(&MixingRequest {
                nodes: 1200,
                seed: Some(1),
                attributes: BTreeMap::from([(
                    "c".to_string(),
                    (0..1200)
                        .map(|_| names[rng.gen_range(0..names.len())].to_string())
                        .collect(),
                )]),
                groups: Some((0..1200).map(|i| Some(format!("g{}", i / size))).collect()),
                mean_degree: Some(mean),
                mixing: BTreeMap::from([("c".to_string(), within_target(within))]),
                ..MixingRequest::default()
            })?;
            let found = (graph.edges.len(), graph.unmet_degrees);
            assert_eq!(found, (ties, 0), "within {within}, groups of {size}");
        }
        Ok(())
    }

    #[test]
    fn finishing_the_degrees_stays_close_to_the_targets() -> Result {
        // Splits that ignore the budgets, or do not count themselves in, give 0.54 or 0.55.
        let rng = &mut seeded_rng(Some(3));
        let graph = generate_mixing_graph(&MixingRequest {
            nodes: 9600,
            seed: Some(1),
            attributes: BTreeMap::from([(
                "c".to_string(),
                (0..9600)
                    .map(|_| ["a", "b"][rng.gen_range(0..2)].to_string())
                    .collect(),
            )]),
            groups: Some((0..9600).map(|i| Some(format!("g{}", i / 8))).collect()),
            mean_degree: Some(3.0),
            mixing: BTreeMap::from([("c".to_string(), within_target(0.5))]),
            ..MixingRequest::default()
        })?;
        assert_eq!(graph.unmet_degrees, 0);
        let within = graph.mixing["c"].within.ok_or("within")?;
        assert!((within - 0.5).abs() < 0.025, "{within}");
        Ok(())
    }

    #[test]
    fn extra_ties_do_not_follow_the_order_of_the_nodes() -> Result {
        let rng = &mut seeded_rng(Some(1));
        let request = MixingRequest {
            nodes: 1000,
            mean_degree: Some(1.5),
            ..MixingRequest::default()
        };
        let (wanted, _) = wanted_degrees(&request, &[999; 1000], &[Some(0); 1000], rng)?;
        let early = wanted[..500].iter().filter(|&&d| d == 2).count();
        assert!((200..300).contains(&early), "{early} of 500");

        // 200 odd groups of three: 100 of them take one more end, the others are returned.
        let mut degrees = vec![1; 600];
        let groups: Vec<Option<usize>> = (0..600).map(|u| Some(u / 3)).collect();
        let leaving = even_groups(&mut degrees, &[2; 600], &groups, rng);
        assert_eq!(leaving.len(), 100);
        let early = leaving.iter().filter(|nodes| nodes[0] < 300).count();
        assert!((30..70).contains(&early), "{early} of 100");
        let graph = generate_mixing_graph(&MixingRequest {
            nodes: 600,
            seed: Some(1),
            mean_degree: Some(1.0),
            groups: Some(groups.iter().map(|g| Some(format!("{g:?}"))).collect()),
            ..MixingRequest::default()
        })?;
        assert_eq!((graph.edges.len(), graph.unmet_degrees), (300, 0));
        // Whoever takes one more end, or is left without a tie, can be any of the three.
        for (degrees, changed) in [(degrees, 2), (degrees_of(600, &graph.edges), 0)] {
            for place in 0..3 {
                let there = (0..200).filter(|g| degrees[3 * g + place] == changed);
                let there = there.count();
                assert!(
                    (16..60).contains(&there),
                    "degree {changed}, place {place}: {there} of 100"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn mean_degree_is_the_one_asked_for() -> Result {
        for (mean, spread, max_degree) in [
            (0.3, 0.0, None),
            (1.5, 0.0, None),
            (2.4, 0.0, None),
            (2.5, 0.0, None),
            (10.0, 1.5, Some(20)),
        ] {
            for directed in [false, true] {
                let graph = generate_mixing_graph(&MixingRequest {
                    nodes: 2000,
                    seed: Some(1),
                    mean_degree: Some(mean),
                    degree_spread: spread,
                    max_degree,
                    directed,
                    ..MixingRequest::default()
                })?;
                assert_eq!(graph.wanted_degree, Some(mean));
                assert_eq!(graph.mean_degree, Some(mean), "directed {directed}");
                if let (Some(cap), false) = (max_degree, directed) {
                    assert!(degrees_of(2000, &graph.edges).iter().all(|&d| d <= cap));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn mean_degree_is_kept_with_small_groups() -> Result {
        let request = |sizes: &[usize], mean: f64| MixingRequest {
            nodes: sizes.iter().sum(),
            seed: Some(1),
            mean_degree: Some(mean),
            groups: Some(
                sizes
                    .iter()
                    .enumerate()
                    .flat_map(|(g, &size)| vec![Some(format!("g{g}")); size])
                    .collect(),
            ),
            ..MixingRequest::default()
        };
        for (request, ties) in [
            // Three ties each make 15 tie ends in a household of five: one was always lost.
            (request(&[5; 200], 3.0), 1500),
            // The pairs hold one tie each and the lone node none: the large group makes up for
            // the pairs, and the lone node does not count.
            (request(&[16, 2, 2, 1], 4.0), 40),
            // No graph of three nodes has the degrees 2, 0, 0 or 2, 2, 0.
            (request(&[3; 2000], 0.2), 600),
            (request(&[3; 2000], 1.8), 5400),
        ] {
            let graph = generate_mixing_graph(&request)?;
            assert_eq!((graph.edges.len(), graph.unmet_degrees), (ties, 0));
            assert_eq!(graph.mean_degree, request.mean_degree);
        }
        // Two odd groups of five, at most three ties each: only one of them can take one more.
        let groups: Vec<Option<usize>> = (0..10).map(|u| Some(u / 5)).collect();
        let orders = [
            ([3, 3, 3, 3, 3, 3, 3, 3, 2, 2], 0, [15, 14]),
            ([3, 3, 3, 2, 2, 3, 3, 3, 3, 3], 5, [14, 15]),
        ];
        for (seed, (mut degrees, full, sums)) in (0..20).zip(orders.into_iter().cycle()) {
            let rng = &mut seeded_rng(Some(seed));
            let leaving = even_groups(&mut degrees, &[3; 10], &groups, rng);
            assert_eq!(leaving, [Vec::from_iter(full..full + 5)], "seed {seed}");
            let found = [&degrees[..5], &degrees[5..]].map(|group| group.iter().sum::<usize>());
            assert_eq!(found, sums, "seed {seed}");
        }
        // Two full groups of three: either of the two pairs with free places takes their ends.
        let groups = [0, 0, 0, 1, 1, 1, 2, 2, 3, 3].map(Some);
        let taking: HashSet<usize> = (0..20)
            .filter_map(|seed| {
                let mut degrees = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0];
                even_groups(&mut degrees, &[1; 10], &groups, &mut seeded_rng(Some(seed)));
                degrees[6..].iter().position(|&d| d == 1)
            })
            .collect();
        assert_eq!(taking, HashSet::from([0, 2]));
        // One tie each at most: a group of three has one tie, and the large group must make up
        // for the people left alone, whether its own number of ends is odd or even.
        for seed in 0..20 {
            for (sizes, mean, ties) in [
                ([3, 3, 3, 3, 10], 9.0 / 11.0, 9),
                ([3, 3, 3, 3, 11], 18.0 / 23.0, 9),
            ] {
                let graph = generate_mixing_graph(&MixingRequest {
                    seed: Some(seed),
                    max_degree: Some(1),
                    ..request(&sizes, mean)
                })?;
                let found = (graph.edges.len(), graph.unmet_degrees);
                assert_eq!(found, (ties, 0), "seed {seed}, {sizes:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn whoever_has_no_partner_is_the_one_left_alone() -> Result {
        // Households of three who only tie alike: two of them always can.
        let rng = &mut seeded_rng(Some(7));
        let graph = generate_mixing_graph(&MixingRequest {
            nodes: 3000,
            seed: Some(1),
            attributes: BTreeMap::from([(
                "sex".to_string(),
                (0..3000)
                    .map(|_| ["f", "m"][rng.gen_range(0..2)].to_string())
                    .collect(),
            )]),
            groups: Some((0..3000).map(|i| Some(format!("h{}", i / 3))).collect()),
            mean_degree: Some(1.0),
            mixing: BTreeMap::from([("sex".to_string(), within_target(1.0))]),
            ..MixingRequest::default()
        })?;
        let tied: HashSet<usize> = graph.edges.iter().map(|&(a, _)| a / 3).collect();
        assert_eq!(tied.len(), 1000);
        assert_eq!(graph.mixing["sex"].within, Some(1.0));
        Ok(())
    }

    #[test]
    fn odd_groups_that_nobody_can_help_keep_their_ties() -> Result {
        // One tie each in households of three: every one has room for its couple, and leaves one
        // person out. Lowering a degree there takes the couple away when it falls on the `f`.
        let graph = generate_mixing_graph(&MixingRequest {
            nodes: 900,
            seed: Some(1),
            attributes: BTreeMap::from([(
                "sex".to_string(),
                (0..900)
                    .map(|i| ["f", "m", "m"][i % 3].to_string())
                    .collect(),
            )]),
            groups: Some((0..900).map(|i| Some(format!("h{}", i / 3))).collect()),
            mean_degree: Some(1.0),
            max_degree: Some(1),
            mixing: BTreeMap::from([("sex".to_string(), within_target(0.0))]),
            ..MixingRequest::default()
        })?;
        assert_eq!((graph.edges.len(), graph.unmet_degrees), (300, 300));
        Ok(())
    }

    #[test]
    fn a_mean_degree_above_the_limits_is_refused() -> Result {
        let request = |nodes: usize, mean: f64, max_degree: Option<usize>| MixingRequest {
            nodes,
            seed: Some(1),
            mean_degree: Some(mean),
            max_degree,
            ..MixingRequest::default()
        };
        for (refused, highest) in [
            (request(50, 21.0, Some(20)), "above 20,"),
            (request(5, 10.0, None), "above 4,"),
        ] {
            let error = generate_mixing_graph(&refused)
                .err()
                .ok_or("accepted")?
                .to_string();
            assert!(error.contains(highest), "{error}");
        }
        let complete = generate_mixing_graph(&request(5, 4.0, None))?;
        assert_eq!(complete.edges.len(), 10);
        Ok(())
    }

    #[test]
    fn a_matrix_category_no_node_has_is_refused() -> Result {
        let request = |directed: bool, shares: &[(&str, &str, f64)]| MixingRequest {
            nodes: 2000,
            seed: Some(1),
            attributes: BTreeMap::from([(
                "c".to_string(),
                (0..2000).map(|i| ["a", "b"][i % 2].to_string()).collect(),
            )]),
            mean_degree: Some(6.0),
            directed,
            mixing: BTreeMap::from([("c".to_string(), matrix_target(shares))]),
            ..MixingRequest::default()
        };
        for (directed, ties) in [(false, 6000), (true, 12_000)] {
            // `B` for `b`: half the ties were missing and the target was reported as reached.
            let misspelt = request(directed, &[("a", "a", 0.5), ("B", "B", 0.5)]);
            let error = generate_mixing_graph(&misspelt)
                .err()
                .ok_or("accepted")?
                .to_string();
            assert!(error.contains("'B'") && error.contains("a, b"), "{error}");
            // A share of 0 asks for nothing, so any category can have one.
            let absent = request(
                directed,
                &[("a", "a", 0.5), ("b", "b", 0.5), ("b", "Z", 0.0)],
            );
            assert_eq!(generate_mixing_graph(&absent)?.edges.len(), ties);
        }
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
            let cells = [
                DirectedGroupBlock::new(0, vec![0, 1], &popularity),
                DirectedGroupBlock::new(1, vec![2, 3], &popularity),
            ];
            let factors = [1.0, 1.0];
            let block_dist = WeightedIndex::new([pop0 + 1.0, 2.0]).ok();
            let mut picked = HashMap::new();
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
                    block_dist.as_ref(),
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

    #[test]
    fn remaining_draws_follow_the_weights() {
        // Node 0 follows 3 of the 7 others. The expected chances of being followed come from
        // the 210 ordered draws without repeat, each node weighing `factor x popularity`.
        let popularity = [0.5, 1.0, 0.01, 0.2, 0.9, 0.001, 0.3, 0.05];
        let expected = [0.0, 0.9971, 0.0981, 0.3761, 0.8841, 0.0020, 0.5446, 0.0981];
        let cells = [
            DirectedGroupBlock::new(0, vec![0, 1, 2], &popularity),
            DirectedGroupBlock::new(1, vec![3, 4, 5, 6, 7], &popularity),
        ];
        let mut rng = seeded_rng(Some(42));
        let trials = 20_000usize;
        let mut followed = [0usize; 8];
        for _ in 0..trials {
            let mut picked = HashMap::new();
            let mut edges = Vec::new();
            sample_node_remaining_exact(
                0,
                0,
                3,
                &cells,
                &[1.0, 0.2],
                &popularity,
                &mut picked,
                &mut edges,
                &mut rng,
            );
            assert_eq!((picked.len(), edges.len()), (3, 3));
            for (_, v) in edges {
                followed[v] += 1;
            }
        }
        for (v, (&count, chance)) in followed.iter().zip(expected).enumerate() {
            let got = to_f64(count) / to_f64(trials);
            assert!((got - chance).abs() < 0.015, "node {v}: {got} for {chance}");
        }
    }

    #[test]
    fn very_uneven_popularities_still_give_every_tie() -> Result {
        // Each node follows 10 of the 11 others. The popularities are so far apart that the
        // rounding of one hides the others: half of these seeds used to loop for ever.
        for seed in 0..20 {
            let graph = generate_mixing_graph(&MixingRequest {
                nodes: 12,
                seed: Some(seed),
                mean_degree: Some(10.0),
                directed: true,
                popularity_spread: 40.0,
                ..MixingRequest::default()
            })?;
            assert_eq!((graph.edges.len(), graph.unmet_degrees), (120, 0));
        }
        Ok(())
    }

    #[test]
    fn within_targets_near_one_keep_the_ties_of_isolated_nodes() -> Result {
        // In groups of five with nine combinations of categories, most nodes share theirs with
        // nobody. The factor of the other combinations reached 0, and they followed nobody.
        let rng = &mut seeded_rng(Some(3));
        let mut column = || -> Vec<String> {
            (0..1000)
                .map(|_| ["a", "b", "c"][rng.gen_range(0..3)].to_string())
                .collect()
        };
        let mut request = MixingRequest {
            nodes: 1000,
            seed: Some(1),
            attributes: BTreeMap::from([("c".to_string(), column()), ("d".to_string(), column())]),
            groups: Some((0..1000).map(|i| Some(format!("g{}", i / 5))).collect()),
            degrees: Some(vec![2; 1000]),
            directed: true,
            ..MixingRequest::default()
        };
        for within in [0.999_999, 1.0] {
            request.mixing = ["c", "d"]
                .map(|name| (name.to_string(), within_target(within)))
                .into();
            let graph = generate_mixing_graph(&request)?;
            if within < 1.0 {
                assert_eq!((graph.edges.len(), graph.unmet_degrees), (2000, 0));
            } else {
                // Exactly 1 still forbids every other tie.
                assert_eq!(graph.mixing["c"].within, Some(1.0));
                assert_eq!(graph.mixing["d"].within, Some(1.0));
            }
        }
        Ok(())
    }

    #[test]
    fn a_node_alone_in_its_category_keeps_its_ties() -> Result {
        // `x` can follow nobody of its own category, whatever share the matrix gives it. With
        // the rounding error of an empty share instead of 0, it followed nobody at all.
        let n = 20;
        for seed in 0..20 {
            let graph = generate_mixing_graph(&MixingRequest {
                nodes: n,
                seed: Some(seed),
                attributes: BTreeMap::from([(
                    "c".to_string(),
                    (0..n)
                        .map(|i| if i == 0 { "x" } else { ["a", "b"][i % 2] }.to_string())
                        .collect(),
                )]),
                mean_degree: Some(4.0),
                directed: true,
                popularity_spread: 1.0,
                mixing: BTreeMap::from([(
                    "c".to_string(),
                    matrix_target(&[
                        ("x", "x", 1.0),
                        ("x", "a", 1.0),
                        ("x", "b", 1.0),
                        ("a", "x", 1.0),
                        ("a", "a", 1.0),
                        ("a", "b", 1.0),
                        ("b", "x", 1.0),
                        ("b", "a", 1.0),
                        ("b", "b", 1.0),
                    ]),
                )]),
                ..MixingRequest::default()
            })?;
            assert_eq!((graph.edges.len(), graph.unmet_degrees), (4 * n, 0));
        }
        Ok(())
    }

    #[test]
    fn categories_counted_as_one_give_the_same_fit() -> Result {
        // A second target on an attribute with a single category changes nothing, but it makes
        // the fit go through every pair of categories.
        let n = 2000;
        let alone = MixingRequest {
            nodes: n,
            seed: Some(1),
            attributes: BTreeMap::from([
                (
                    "c".to_string(),
                    (0..n).map(|i| format!("c{}", i * i / 40_000)).collect(),
                ),
                ("one".to_string(), vec!["x".to_string(); n]),
            ]),
            mean_degree: Some(5.0),
            directed: true,
            popularity_spread: 1.0,
            mixing: BTreeMap::from([("c".to_string(), within_target(0.4))]),
            ..MixingRequest::default()
        };
        let mut both = alone.clone();
        both.mixing.insert("one".to_string(), within_target(1.0));
        let graph = generate_mixing_graph(&alone)?;
        assert_eq!(graph.edges, generate_mixing_graph(&both)?.edges);
        let within = graph.mixing["c"].within.ok_or("within")?;
        assert!((within - 0.4).abs() < 0.03, "target 0.4, got {within}");
        Ok(())
    }
}
