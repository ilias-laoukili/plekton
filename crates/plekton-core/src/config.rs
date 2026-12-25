// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Config-driven JSON entry points (`generate_from_config_native`,
//! `validate_config_warn`).

use serde::Deserialize;

use crate::{
    ba::generate_ba_core,
    csbm::{generate_csbm, CsbmConfig},
    output::{csbm_result_to_graph_output_v2, sbm_result_to_graph_output_v2},
    sampling::DegreeCorrection,
    sbm::{generate_sbm_from_fit, BlockAssignment, BlockConnection, SbmFit},
    SynthGraphError,
};

// Config-driven API
//
// Single Rust entry point: `generate_from_config_native`. Parses the
// canonical graph-JSON contract and returns a pretty-printed JSON string
// on success or a `SynthGraphError` on failure. The Python-facing wrapper
// lives in the `plekton-python` crate.

/// Config-driven generation request parsed from the JSON config.
///
/// Unknown keys are refused, here and in [`ConfigParameters`], so a misspelt
/// key fails instead of silently taking its default.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenerationConfig {
    /// Backbone generator to invoke: `"sbm"`, `"csbm"`, or `"ba"`.
    pub model_type: String,
    /// Optional fixed PRNG seed; omit for entropy seeding.
    pub seed: Option<u64>,
    /// Generator-specific parameters; see [`ConfigParameters`].
    pub parameters: ConfigParameters,
}

/// Neutral homophily when a model does not use it (see [`ConfigParameters::homophily`]).
/// 0.5 is the no-community-preference point, so an accidental omission on a
/// block model degrades to "no structure" rather than to a silent strong prior.
const fn default_homophily() -> f64 {
    0.5
}

/// Neutral average degree when a model does not use it. Chosen above the
/// validator's `< 1.0` "likely disconnected" warning so an omission on a block
/// model is not additionally flagged for a value the user never supplied.
const fn default_avg_degree() -> f64 {
    1.0
}

/// Parameters block within a [`GenerationConfig`].
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfigParameters {
    /// Target number of nodes in the generated graph.
    pub n_nodes: usize,
    /// Number of communities / blocks.
    pub n_communities: usize,
    /// Requested homophily (fraction of edges within blocks); in `[0, 1]`.
    ///
    /// Optional because Barabási–Albert has no block structure to be homophilous
    /// about — its edges follow preferential attachment. The validator already
    /// skips this field for `ba` (`if !is_ba`), so requiring it at parse time only
    /// forced BA users to invent a value their model ignores.
    #[serde(default = "default_homophily")]
    pub homophily: f64,
    /// Target average degree across the whole graph.
    ///
    /// Optional for the same reason: BA's degree distribution is set by `m`, not
    /// by a target average. Skipped by the validator for `ba`. Refused when the
    /// communities are too small to reach it at the given homophily.
    #[serde(default = "default_avg_degree")]
    pub avg_degree: f64,
    /// cSBM feature dimension; falls back to 16 if omitted.
    #[serde(default)]
    pub features_dim: Option<usize>,
    /// cSBM centroid scale `μ`; controls how easy class separation is.
    #[serde(default)]
    pub mu: Option<f64>,
    /// DC-SBM Pareto exponent `γ` for degree heterogeneity; must be > 2. Near 2 the
    /// average degree falls below `avg_degree`, because probabilities are clipped at 1.
    #[serde(default)]
    pub theta_exponent: Option<f64>,
    /// cSBM per-node label-noise probability; in `[0, 1]`.
    #[serde(default)]
    pub feat_noise_ratio: Option<f64>,
    /// cSBM feature noise distribution: `"gaussian"`, `"uniform"`, or `"laplacian"`.
    #[serde(default)]
    pub feature_dist: Option<String>,
    /// When `true`, the cSBM generator stitches components until the graph
    /// becomes connected.
    #[serde(default)]
    pub ensure_connected: bool,
    /// Barabási–Albert — edges added per new node (≥ 1). Standard literature name.
    #[serde(default)]
    pub m: Option<usize>,
    /// Barabási–Albert — initial clique size (≥ `m`, < `n_nodes`). Standard literature name.
    #[serde(default)]
    pub m0: Option<usize>,
    /// A fitted K×K mixing matrix, row-major, symmetric, entries in `[0, 1]`.
    ///
    /// Supplying it overrides `homophily`/`avg_degree` on the SBM path entirely.
    /// Those two scalars cannot express a `B` in which one block talks to exactly
    /// one other, which is what an estimator run on a real network produces.
    #[serde(default)]
    pub b_matrix: Option<Vec<f64>>,
    /// Fitted block sizes, in block order, summing to `n_nodes`.
    ///
    /// Without this a fit is applied to near-equal blocks, so a measured `B` and
    /// a measured θ are realised on a partition that is not the one they were
    /// measured on — which reproduces neither the density nor the degrees.
    #[serde(default)]
    pub block_sizes: Option<Vec<usize>>,
    /// A fitted per-node θ, one entry per node in node order.
    ///
    /// Mutually exclusive with `theta_exponent`: that one asks the generator to
    /// *draw* a degree correction, this one supplies a measured one, and a config
    /// carrying both is refused rather than silently resolved.
    #[serde(default)]
    pub theta: Option<Vec<f64>>,
}

/// Warns about the shape of a supplied fit — a mixing matrix, block sizes, a
/// per-node θ — without deciding anything.
///
/// Split out of [`validate_config_warn`] to keep that function under the
/// complexity gate, and kept in warning form deliberately: the generator refuses
/// these for real. A validator that only warns and a generator that only refuses
/// would disagree, so both check and only one of them stops.
fn warn_about_supplied_fit(params: &ConfigParameters, warnings: &mut Vec<String>) {
    if params.theta.is_some() && params.theta_exponent.is_some() {
        warnings.push(
            "both theta and theta_exponent are set — one supplies a measured degree \
             correction and the other asks for a drawn one; generation will refuse"
                .to_owned(),
        );
    }
    if let Some(theta) = params.theta.as_ref() {
        if theta.len() != params.n_nodes {
            warnings.push(format!(
                "theta has {} entries but n_nodes is {} — one weight per node is required",
                theta.len(),
                params.n_nodes
            ));
        }
        if theta
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
        {
            warnings.push(
                "theta holds a non-finite or negative weight; a degree correction is a \
                 non-negative multiplier"
                    .to_owned(),
            );
        }
    }
    if let Some(sizes) = params.block_sizes.as_ref() {
        let total = sizes.iter().try_fold(0usize, |acc, &s| acc.checked_add(s));
        match total {
            Some(total) if total != params.n_nodes => {
                warnings.push(format!(
                    "block_sizes sum to {total} but n_nodes is {}",
                    params.n_nodes
                ));
            }
            None => warnings.push("block_sizes sum overflows usize".to_owned()),
            Some(_) => {}
        }
        if sizes.len() != params.n_communities {
            warnings.push(format!(
                "block_sizes names {} blocks but n_communities is {}",
                sizes.len(),
                params.n_communities
            ));
        }
        if sizes.contains(&0) {
            warnings.push(
                "block_sizes contains an empty block; it has no theta to normalise and no \
                 density to reproduce"
                    .to_owned(),
            );
        }
    }
    if let Some(matrix) = params.b_matrix.as_ref() {
        let side = params.n_communities;
        if let Some(expected) = side.checked_mul(side) {
            if matrix.len() == expected {
                for row in 0..side {
                    for col in (row + 1)..side {
                        let (upper, lower) = (matrix[row * side + col], matrix[col * side + row]);
                        if (upper - lower).abs() > 1e-9 {
                            warnings.push(format!(
                                "b_matrix is not symmetric at [{row},{col}]: \
                             {upper} != {lower}"
                            ));
                            break;
                        }
                    }
                }
            } else {
                warnings.push(format!(
                    "b_matrix has {} entries but n_communities² is {expected}",
                    matrix.len(),
                ));
            }
        } else {
            warnings.push(format!("n_communities ({side})² overflows usize"));
        }
        if matrix
            .iter()
            .any(|prob| !prob.is_finite() || !(0.0..=1.0).contains(prob))
        {
            warnings.push("b_matrix holds a value outside [0, 1] or a non-finite one".to_owned());
        }
    }
}

fn warn_about_block_model(model: &str, params: &ConfigParameters, warnings: &mut Vec<String>) {
    if params.b_matrix.is_none() {
        match sbm_edge_probs(params) {
            Err(refusal) => warnings.push(format!("{refusal} — generation will refuse")),
            Ok((p_in, _)) => {
                if params.avg_degree < 1.0 {
                    warnings.push(format!(
                        "avg_degree ({}) too low — graph likely disconnected",
                        params.avg_degree
                    ));
                }
                if (params.homophily - 0.5).abs() < 0.05 {
                    warnings.push(format!(
                        "homophily ({:.2}) near 0.5 — community structure very weak",
                        params.homophily
                    ));
                }
                if p_in > 0.5 {
                    warnings.push(format!("dense intra-block connections (p_in ≈ {p_in:.2})"));
                }
            }
        }
    }

    if model == "csbm" {
        if params.theta.is_some() {
            warnings
                .push("csbm does not support per-node theta — generation will refuse".to_owned());
        }
        if params.block_sizes.is_some() {
            warnings.push(
                "csbm does not support explicit block_sizes — generation will refuse".to_owned(),
            );
        }
        let feat_dim = params.features_dim.unwrap_or(16);
        let mu = params.mu.unwrap_or(1.0);
        if mu < 0.5 && feat_dim < 8 {
            warnings.push(format!(
                "cSBM features essentially noise (mu={mu:.2}, feat_dim={feat_dim})"
            ));
        }
        if mu > 10.0 {
            warnings.push(format!(
                "cSBM mu ({mu:.1}) very large — class separation trivial; \
                 not a challenging benchmark"
            ));
        }
        if feat_dim > params.n_nodes {
            warnings.push(format!(
                "feat_dim ({feat_dim}) exceeds n_nodes ({}) — \
                 features overdetermined; GNN will overfit trivially",
                params.n_nodes
            ));
        }
    }

    warn_about_supplied_fit(params, warnings);

    if let Some(theta) = params.theta_exponent {
        if !theta.is_finite() || theta <= 2.0 {
            warnings.push(format!(
                "theta_exponent ({theta}) must be finite and > 2.0 — generation will refuse"
            ));
        } else if theta <= 2.1 {
            warnings.push(format!(
                "theta_exponent ({theta:.3}) is near the DC-SBM phase transition \
                 [2.0, 2.1] — degree distribution may be unstable"
            ));
        }
    }
}

/// Refuses a parameter that is set but that the chosen model never reads.
///
/// `homophily` and `avg_degree` are not covered for `ba`: they have defaults, so an
/// explicit value cannot be told from a missing one.
fn refuse_unused_parameters(model: &str, params: &ConfigParameters) -> Result<(), SynthGraphError> {
    let features = [
        ("features_dim", params.features_dim.is_some()),
        ("mu", params.mu.is_some()),
        ("feature_dist", params.feature_dist.is_some()),
        ("feat_noise_ratio", params.feat_noise_ratio.is_some()),
        ("ensure_connected", params.ensure_connected),
    ];
    let growth = [("m", params.m.is_some()), ("m0", params.m0.is_some())];
    let blocks = [
        ("theta_exponent", params.theta_exponent.is_some()),
        ("b_matrix", params.b_matrix.is_some()),
        ("block_sizes", params.block_sizes.is_some()),
        ("theta", params.theta.is_some()),
    ];
    let unused = match model {
        "sbm" => [&features[..], &growth[..]].concat(),
        "csbm" => growth.to_vec(),
        "ba" => [&features[..], &blocks[..]].concat(),
        _ => Vec::new(),
    };
    if let Some((name, _)) = unused.iter().find(|(_, is_set)| *is_set) {
        return Err(SynthGraphError::InvalidParameter(format!(
            "model_type '{model}' does not use {name}; remove it or choose another model_type"
        )));
    }
    Ok(())
}

/// Validates a generation config JSON and returns a list of human-readable warnings.
///
/// Never fails or panics. If the JSON cannot be parsed, returns a single warning.
/// Call this before `generate_from_config_native` to surface potential issues early.
#[must_use]
pub fn validate_config_warn(config_json: &str) -> Vec<String> {
    let config: GenerationConfig = match serde_json::from_str(config_json) {
        Ok(parsed) => parsed,
        Err(err) => return vec![format!("Could not pre-validate config: {err}")],
    };
    let params = &config.parameters;
    let model = config.model_type.as_str();
    let is_ba = model == "ba";
    let mut warnings = Vec::new();

    if !matches!(model, "sbm" | "csbm" | "ba") {
        warnings.push(format!(
            "unknown model_type '{model}' (expected 'sbm', 'csbm', or 'ba')"
        ));
        return warnings;
    }

    if let Err(refusal) = refuse_unused_parameters(model, params) {
        warnings.push(format!("{refusal} — generation will refuse"));
    }

    if params.n_nodes < 10 {
        warnings.push(format!(
            "very small graph ({} nodes) — results unreliable; use n_nodes ≥ 10",
            params.n_nodes
        ));
    }

    if params.n_communities == 0 || params.n_communities > params.n_nodes {
        warnings.push(format!(
            "n_communities ({}) must be in 1..={} — generation will refuse",
            params.n_communities, params.n_nodes
        ));
    } else if params.n_communities > params.n_nodes / 4 {
        warnings.push(format!(
            "blocks too small ({} communities, {} nodes) — community statistics unreliable",
            params.n_communities, params.n_nodes
        ));
    }

    if is_ba {
        let m = params.m.unwrap_or(2);
        let m0 = params.m0.unwrap_or(m);
        if m == 0 || m0 < m || m0 >= params.n_nodes {
            warnings.push(format!(
                "invalid BA parameters (m={m}, m0={m0}, n_nodes={}) — generation will refuse",
                params.n_nodes
            ));
        }
    } else {
        warn_about_block_model(model, params, &mut warnings);
    }

    warnings
}

/// Validates SBM config scalars and derives `(p_in, p_out)`, using the exact
/// unequal-block formula for explicit `block_sizes` and an `O(1)` formula for
/// balanced blocks (avoiding unbounded allocations before size checks).
#[allow(
    clippy::suboptimal_flops,
    reason = "matches block_edge_probs two-op IEEE rounding"
)]
fn sbm_edge_probs(params: &ConfigParameters) -> Result<(f64, f64), SynthGraphError> {
    crate::sampling::check_size("n_nodes", params.n_nodes)?;
    if !params.homophily.is_finite() || !(0.0..=1.0).contains(&params.homophily) {
        return Err(SynthGraphError::InvalidParameter(format!(
            "homophily must be finite and in [0, 1], got {}",
            params.homophily
        )));
    }
    if !params.avg_degree.is_finite() || params.avg_degree < 0.0 {
        return Err(SynthGraphError::InvalidParameter(format!(
            "avg_degree must be finite and >= 0, got {}",
            params.avg_degree
        )));
    }
    if let Some(sizes) = params.block_sizes.as_ref() {
        // Else sizes that do not add up would be reported as an unreachable degree.
        let total = sizes
            .iter()
            .fold(0usize, |acc, &size| acc.saturating_add(size));
        if total != params.n_nodes {
            return Err(SynthGraphError::InvalidParameter(format!(
                "block sizes sum to {total}, not n_nodes ({})",
                params.n_nodes
            )));
        }
        return crate::sampling::block_edge_probs(
            sizes,
            params.n_nodes,
            params.homophily,
            params.avg_degree,
        );
    }
    if params.n_communities == 0 || params.n_communities > params.n_nodes {
        return Err(SynthGraphError::InvalidParameter(format!(
            "n_communities ({}) must be in 1..=n_nodes ({})",
            params.n_communities, params.n_nodes
        )));
    }
    let base = params.n_nodes / params.n_communities;
    let rem = params.n_nodes % params.n_communities;
    let big_f = plekton_metrics::count_to_f64(base + 1);
    let small_f = plekton_metrics::count_to_f64(base);
    let rem_f = plekton_metrics::count_to_f64(rem);
    let rest_f = plekton_metrics::count_to_f64(params.n_communities - rem);
    let sum_sk_sk1 = rem_f * (big_f * (big_f - 1.0)) + rest_f * (small_f * (small_f - 1.0));
    let sum_sk2 = rem_f * (big_f * big_f) + rest_f * (small_f * small_f);
    crate::sampling::edge_probs_from_sums(
        params.n_nodes,
        sum_sk_sk1,
        sum_sk2,
        params.homophily,
        params.avg_degree,
    )
}

/// Parses the canonical config JSON contract,
/// dispatches to the right backbone generator, computes graph metrics, and
/// returns the pretty-printed JSON graph as a `String`.
///
/// The output JSON conforms to [`crate::GraphOutput`]; the input JSON must match
/// [`GenerationConfig`].
///
/// # JSON input format
/// ```json
/// {
///   "model_type": "csbm",
///   "seed": 42,
///   "parameters": {
///     "n_nodes": 500, "n_communities": 5,
///     "homophily": 0.8, "avg_degree": 10.0,
///     "features_dim": 16, "mu": 1.0,
///     "theta_exponent": null, "feat_noise_ratio": 0.0
///   }
/// }
/// ```
///
/// `model_type` is `"sbm"`, `"csbm"` or `"ba"`. A parameter set for a model that does
/// not use it is refused, except `homophily` and `avg_degree`, which `ba` ignores.
///
/// # Errors
/// Propagates [`SynthGraphError::InvalidParameter`] for malformed JSON, an unknown
/// `model_type` or a parameter the model does not use, and any error raised by the
/// underlying generator.
pub fn generate_from_config_native(config_json: &str) -> Result<String, SynthGraphError> {
    let config: GenerationConfig = serde_json::from_str(config_json).map_err(|parse_err| {
        SynthGraphError::InvalidParameter(format!("Config parse error: {parse_err}"))
    })?;

    let params = &config.parameters;
    refuse_unused_parameters(&config.model_type, params)?;
    match config.model_type.as_str() {
        "sbm" => {
            // A supplied theta and a drawn one are different requests, so a config
            // carrying both is refused here rather than resolved by branch order.
            if params.theta.is_some() && params.theta_exponent.is_some() {
                return Err(SynthGraphError::InvalidParameter(
                    "theta and theta_exponent are mutually exclusive: one supplies a measured \
                     degree correction, the other asks the generator to draw one"
                        .into(),
                ));
            }
            if let Some(sizes) = params.block_sizes.as_ref() {
                if sizes.len() != params.n_communities {
                    return Err(SynthGraphError::InvalidParameter(format!(
                        "block_sizes names {} blocks but n_communities is {}",
                        sizes.len(),
                        params.n_communities
                    )));
                }
            }
            let degree_correction = match (params.theta.as_ref(), params.theta_exponent) {
                (Some(theta), _) => DegreeCorrection::Supplied(theta),
                (None, Some(exponent)) => DegreeCorrection::Drawn { exponent },
                (None, None) => DegreeCorrection::Off,
            };
            let connection = if let Some(matrix) = params.b_matrix.as_ref() {
                BlockConnection::Matrix(matrix)
            } else {
                let (p_in, p_out) = sbm_edge_probs(params)?;
                BlockConnection::Uniform { p_in, p_out }
            };
            let fit = SbmFit {
                assignment: params.block_sizes.as_ref().map_or(
                    BlockAssignment::Balanced {
                        n_communities: params.n_communities,
                    },
                    |sizes| BlockAssignment::Sizes(sizes),
                ),
                connection,
                degree_correction,
            };
            let result = generate_sbm_from_fit(params.n_nodes, &fit, config.seed)?;
            let graph = sbm_result_to_graph_output_v2(&result, config.seed);
            Ok(serde_json::to_string_pretty(&graph)?)
        }
        "csbm" => {
            if params.theta.is_some() {
                return Err(SynthGraphError::InvalidParameter(
                    "csbm does not accept supplied theta; use theta_exponent or model_type='sbm'"
                        .into(),
                ));
            }
            if params.block_sizes.is_some() {
                return Err(SynthGraphError::InvalidParameter(
                    "csbm does not accept block_sizes in config JSON; use model_type='sbm' or \
                     class_weights in the Python/Rust API"
                        .into(),
                ));
            }
            let result = generate_csbm(&CsbmConfig {
                n_nodes: params.n_nodes,
                n_communities: params.n_communities,
                homophily: params.homophily,
                avg_degree: params.avg_degree,
                feat_dim: params.features_dim.unwrap_or(16),
                mu: params.mu.unwrap_or(1.0),
                feature_dist: params.feature_dist.as_deref().unwrap_or("gaussian"),
                theta_exponent: params.theta_exponent,
                feat_noise_ratio: params.feat_noise_ratio.unwrap_or(0.0),
                ensure_connected: params.ensure_connected,
                b_matrix: params.b_matrix.as_deref(),
                seed: config.seed,
                ..CsbmConfig::default()
            })?;
            let graph = csbm_result_to_graph_output_v2(&result, config.seed);
            Ok(serde_json::to_string_pretty(&graph)?)
        }
        "ba" => {
            let m = params.m.unwrap_or(2);
            let m0 = params.m0.unwrap_or(m);
            let result =
                generate_ba_core(params.n_nodes, m, m0, params.n_communities, config.seed)?;
            let graph = sbm_result_to_graph_output_v2(&result, config.seed);
            Ok(serde_json::to_string_pretty(&graph)?)
        }
        other => Err(SynthGraphError::InvalidParameter(format!(
            "Unknown model_type: '{other}'. Use 'sbm', 'csbm', or 'ba'"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sbm_config_enforces_block_sizes_len_and_csbm_allows_b_matrix_without_homophily_check() {
        // Mismatched block_sizes length with default n_communities=2 must fail even without b_matrix.
        let bad_sbm = r#"{
            "model_type": "sbm",
            "seed": 1,
            "parameters": {
                "n_nodes": 30,
                "n_communities": 2,
                "block_sizes": [10, 10, 10],
                "p_in": 0.3,
                "p_out": 0.05
            }
        }"#;
        assert!(generate_from_config_native(bad_sbm).is_err());

        // cSBM with explicit b_matrix must not fail even when unused homophily/avg_degree are out of range.
        let csbm_with_b = r#"{
            "model_type": "csbm",
            "seed": 1,
            "parameters": {
                "n_nodes": 20,
                "n_communities": 2,
                "homophily": -1.0,
                "avg_degree": -5.0,
                "b_matrix": [0.4, 0.05, 0.05, 0.4]
            }
        }"#;
        assert!(generate_from_config_native(csbm_with_b).is_ok());

        // Huge n_communities > n_nodes must fail immediately without allocating.
        let huge_comms = r#"{
            "model_type": "sbm",
            "seed": 1,
            "parameters": {
                "n_nodes": 10,
                "n_communities": 1000000000000,
                "homophily": 0.7,
                "avg_degree": 3.0
            }
        }"#;
        assert!(generate_from_config_native(huge_comms).is_err());
    }
}
