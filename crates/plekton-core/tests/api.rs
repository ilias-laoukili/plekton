// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
// Integration-test scaffolding: production-grade lints (panic-on-setup, numeric
// casts, exact float compares, literal grouping) are noise in tests, not signal.
//! Public-API behavior tests for the generation engine (relocated from the
//! in-`lib.rs` test module during the module split). Everything here exercises
//! only the crate's public surface; the unit tests that touch private items
//! (`decode_upper_tri`, `compute_metrics`) stay in `sampling.rs` / `output.rs`.

use plekton::*;

#[test]
fn sbm_rejects_more_communities_than_nodes() -> Result<(), Box<dyn std::error::Error>> {
    let err = generate_sbm_core(5, 10, 0.5, 0.1, None, Some(42))
        .err()
        .ok_or("expected an error")?;
    assert!(
        err.to_string().contains("n_communities"),
        "expected 'n_communities' in error: {err}"
    );
    Ok(())
}

#[test]
fn sbm_allows_equal_communities_and_nodes() -> Result<(), Box<dyn std::error::Error>> {
    generate_sbm_core(5, 5, 0.5, 0.1, None, Some(42))?;
    Ok(())
}

#[test]
fn sbm_dc_rejects_more_communities_than_nodes() {
    assert!(generate_sbm_core(5, 10, 0.5, 0.1, Some(3.0), Some(42)).is_err());
}

#[test]
fn sbm_dc_empty_block_guard_fires() {
    assert!(generate_sbm_core(2, 3, 0.5, 0.1, Some(3.0), Some(1)).is_err());
}

#[test]
fn sbm_dc_equal_communities_and_nodes() -> Result<(), Box<dyn std::error::Error>> {
    generate_sbm_core(4, 4, 0.6, 0.1, Some(3.0), Some(7))?;
    Ok(())
}

/// Test helper — builds a [`NodeJson`] inline so the feature-validation
/// tests can keep their fixtures terse.
const fn make_node(id: usize, community: usize, features: Option<Vec<f64>>) -> NodeJson {
    NodeJson {
        id,
        community: Some(community),
        features,
    }
}

#[test]
fn features_first_present_second_absent_errors() {
    let nodes = vec![make_node(0, 0, Some(vec![1.0, 2.0])), make_node(1, 1, None)];
    assert!(collect_node_features(&nodes).is_err());
}

#[test]
fn features_first_absent_second_present_errors() {
    let nodes = vec![make_node(0, 0, None), make_node(1, 1, Some(vec![1.0, 2.0]))];
    assert!(collect_node_features(&nodes).is_err());
}

#[test]
fn features_inconsistent_dim_errors() {
    let nodes = vec![
        make_node(0, 0, Some(vec![1.0, 2.0])),
        make_node(1, 1, Some(vec![3.0])),
    ];
    assert!(collect_node_features(&nodes).is_err());
}

#[test]
fn features_all_absent_returns_none() -> Result<(), Box<dyn std::error::Error>> {
    let nodes = vec![make_node(0, 0, None), make_node(1, 1, None)];
    assert_eq!(collect_node_features(&nodes)?, None);
    Ok(())
}

#[test]
fn features_empty_graph_returns_none() -> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(collect_node_features(&[])?, None);
    Ok(())
}

#[test]
fn features_consistent_returns_flat_buffer() -> Result<(), Box<dyn std::error::Error>> {
    let nodes = vec![
        make_node(0, 0, Some(vec![1.0, 2.0])),
        make_node(1, 1, Some(vec![3.0, 4.0])),
    ];
    assert_eq!(
        collect_node_features(&nodes)?,
        Some((2, vec![1.0, 2.0, 3.0, 4.0]))
    );
    Ok(())
}

#[test]
fn effective_h_in_unit_interval() -> Result<(), Box<dyn std::error::Error>> {
    let result = generate_csbm(&CsbmConfig {
        n_nodes: 100,
        n_communities: 4,
        homophily: 0.7,
        avg_degree: 5.0,
        feat_dim: 8,
        mu: 1.0,
        seed: Some(42),
        ..CsbmConfig::default()
    })?;
    let effective_h = result
        .effective_h
        .ok_or("a graph with edges has a homophily")?;
    assert!(
        (0.0..=1.0).contains(&effective_h),
        "effective_h={effective_h} not in [0,1]"
    );
    Ok(())
}

#[test]
fn fully_intra_graph_has_effective_h_one() -> Result<(), Box<dyn std::error::Error>> {
    // p_out=0 → all edges are intra-block → effective_h must be 1.0
    let result = generate_sbm_core(20, 4, 0.5, 0.0, None, Some(5))?;
    if !result.canonical_edges.is_empty() {
        assert_eq!(
            result.effective_h.map(f64::to_bits),
            Some(1.0_f64.to_bits())
        );
    }
    Ok(())
}

#[test]
fn an_edgeless_graph_has_no_homophily() -> Result<(), Box<dyn std::error::Error>> {
    // p_in=p_out=0 → no edges → no fraction to measure: None, never a made-up 0.0,
    // and the JSON says why.
    let result = generate_sbm_core(10, 2, 0.0, 0.0, None, Some(0))?;
    assert_eq!(result.canonical_edges, [] as [(i64, i64); 0]);
    assert_eq!(result.effective_h, None);

    let graph = sbm_result_to_graph_output_v2(&result, None);
    assert_eq!(graph.metadata.homophily, None);
    let reasons: Vec<(&str, &str)> = graph
        .metadata
        .metrics_skipped
        .iter()
        .map(|skipped| (skipped.metric.as_str(), skipped.reason.as_str()))
        .collect();
    assert!(
        reasons.contains(&("homophily", "undefined here: the graph has no edges")),
        "{reasons:?}"
    );
    Ok(())
}

#[test]
fn a_single_community_has_homophily_one_everywhere() -> Result<(), Box<dyn std::error::Error>> {
    // One block: every edge is intra-community. The generator, its JSON and the
    // metric API agree on 1.0 — the metric no longer reads "all labels 0" as
    // "unlabelled".
    let result = generate_sbm_core(20, 1, 0.3, 0.0, None, Some(3))?;
    assert_ne!(result.canonical_edges, [] as [(i64, i64); 0]);
    assert_eq!(
        result.effective_h.map(f64::to_bits),
        Some(1.0_f64.to_bits())
    );

    let graph = sbm_result_to_graph_output_v2(&result, None);
    assert_eq!(
        graph.metadata.homophily.map(f64::to_bits),
        Some(1.0_f64.to_bits())
    );

    let edges: Vec<(usize, usize)> = result
        .canonical_edges
        .iter()
        .map(|&(u, v)| Ok((usize::try_from(u)?, usize::try_from(v)?)))
        .collect::<Result<_, std::num::TryFromIntError>>()?;
    assert_eq!(
        plekton_metrics::homophily::compute_homophily(&edges, &result.labels)?.map(f64::to_bits),
        Some(1.0_f64.to_bits())
    );
    Ok(())
}

#[test]
fn p_triangle_zero_is_deterministic() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = CsbmConfig {
        n_nodes: 20,
        n_communities: 2,
        homophily: 0.8,
        avg_degree: 5.0,
        feat_dim: 4,
        mu: 1.0,
        seed: Some(99),
        ..CsbmConfig::default()
    };
    let r1 = generate_csbm(&cfg)?;
    let r2 = generate_csbm(&cfg)?;
    assert_eq!(r1.canonical_edges.len(), r2.canonical_edges.len());
    Ok(())
}

#[test]
fn p_triangle_one_never_removes_edges() -> Result<(), Box<dyn std::error::Error>> {
    let base_cfg = CsbmConfig {
        n_nodes: 30,
        n_communities: 2,
        homophily: 0.5,
        avg_degree: 4.0,
        feat_dim: 4,
        mu: 1.0,
        seed: Some(7),
        ..CsbmConfig::default()
    };
    let base = generate_csbm(&base_cfg)?;
    let with_triangles = generate_csbm(&CsbmConfig {
        p_triangle: 1.0,
        ..base_cfg
    })?;
    assert!(with_triangles.canonical_edges.len() >= base.canonical_edges.len());
    Ok(())
}

#[test]
fn ensure_connected_produces_one_component() -> Result<(), Box<dyn std::error::Error>> {
    let result = generate_csbm(&CsbmConfig {
        n_nodes: 50,
        n_communities: 5,
        homophily: 0.5,
        avg_degree: 1.0,
        feat_dim: 4,
        mu: 1.0,
        ensure_connected: true,
        seed: Some(11),
        ..CsbmConfig::default()
    })?;
    let n_nodes = result.n_nodes;
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
    for &(src, dst) in &result.canonical_edges {
        adj[usize::try_from(src).unwrap_or(usize::MAX)]
            .push(usize::try_from(dst).unwrap_or(usize::MAX));
        adj[usize::try_from(dst).unwrap_or(usize::MAX)]
            .push(usize::try_from(src).unwrap_or(usize::MAX));
    }
    let mut visited = vec![false; n_nodes];
    visited[0] = true;
    let mut queue = vec![0usize];
    let mut head = 0;
    while head < queue.len() {
        for &neighbor in &adj[queue[head]] {
            if !visited[neighbor] {
                visited[neighbor] = true;
                queue.push(neighbor);
            }
        }
        head += 1;
    }
    assert!(
        visited.iter().all(|&was_visited| was_visited),
        "graph must be connected"
    );
    Ok(())
}

#[test]
fn ensure_connected_false_does_not_panic() -> Result<(), Box<dyn std::error::Error>> {
    generate_csbm(&CsbmConfig {
        n_nodes: 100,
        n_communities: 10,
        homophily: 0.5,
        avg_degree: 0.001,
        feat_dim: 4,
        mu: 1.0,
        seed: Some(1),
        ..CsbmConfig::default()
    })?;
    Ok(())
}

#[test]
fn gaussian_features_shape_and_finite() -> Result<(), Box<dyn std::error::Error>> {
    let result = generate_csbm(&CsbmConfig {
        n_nodes: 10,
        n_communities: 2,
        homophily: 0.7,
        avg_degree: 3.0,
        feat_dim: 8,
        mu: 1.0,
        feature_dist: "gaussian",
        seed: Some(1),
        ..CsbmConfig::default()
    })?;
    assert_eq!(result.x_flat.len(), result.n_nodes * result.feat_dim);
    assert!(result.x_flat.iter().all(|feat| feat.is_finite()));
    Ok(())
}

#[test]
fn uniform_features_shape_and_finite() -> Result<(), Box<dyn std::error::Error>> {
    let result = generate_csbm(&CsbmConfig {
        n_nodes: 10,
        n_communities: 2,
        homophily: 0.7,
        avg_degree: 3.0,
        feat_dim: 4,
        mu: 1.0,
        feature_dist: "uniform",
        seed: Some(2),
        ..CsbmConfig::default()
    })?;
    assert_eq!(result.x_flat.len(), result.n_nodes * result.feat_dim);
    assert!(result.x_flat.iter().all(|feat| feat.is_finite()));
    Ok(())
}

#[test]
fn laplacian_features_shape_and_finite() -> Result<(), Box<dyn std::error::Error>> {
    let result = generate_csbm(&CsbmConfig {
        n_nodes: 10,
        n_communities: 2,
        homophily: 0.7,
        avg_degree: 3.0,
        feat_dim: 4,
        mu: 1.0,
        feature_dist: "laplacian",
        seed: Some(3),
        ..CsbmConfig::default()
    })?;
    assert_eq!(result.x_flat.len(), result.n_nodes * result.feat_dim);
    assert!(result.x_flat.iter().all(|feat| feat.is_finite()));
    Ok(())
}

#[test]
fn sbm_json_round_trip_preserves_structure() -> Result<(), Box<dyn std::error::Error>> {
    let result = generate_sbm_core(20, 3, 0.5, 0.1, None, Some(77))?;
    let graph_out = sbm_result_to_graph_output_v2(&result, None);
    let json = serde_json::to_string(&graph_out)?;
    let parsed: GraphOutput = serde_json::from_str(&json)?;
    assert_eq!(parsed.nodes.len(), result.n_nodes);
    assert_eq!(parsed.edges.len(), result.canonical_edges.len());
    let orig: std::collections::HashSet<(usize, usize)> = result
        .canonical_edges
        .iter()
        .map(|&(src, dst)| {
            (
                usize::try_from(src).unwrap_or(usize::MAX),
                usize::try_from(dst).unwrap_or(usize::MAX),
            )
        })
        .collect();
    let parsed_set: std::collections::HashSet<(usize, usize)> = parsed
        .edges
        .iter()
        .map(|edge| (edge.source, edge.target))
        .collect();
    assert_eq!(orig, parsed_set);
    Ok(())
}

#[test]
fn csbm_json_round_trip_preserves_features() -> Result<(), Box<dyn std::error::Error>> {
    let result = generate_csbm(&CsbmConfig {
        n_nodes: 8,
        n_communities: 2,
        homophily: 0.7,
        avg_degree: 3.0,
        feat_dim: 4,
        mu: 1.0,
        seed: Some(5),
        ..CsbmConfig::default()
    })?;
    let graph_out = csbm_result_to_graph_output_v2(&result, None);
    let json = serde_json::to_string(&graph_out)?;
    let parsed: GraphOutput = serde_json::from_str(&json)?;
    for (node_idx, node) in parsed.nodes.iter().enumerate() {
        let feats = node.features.as_ref().ok_or("expected a value")?;
        assert_eq!(feats.len(), result.feat_dim);
        for (feat_idx, &orig) in result.x_flat
            [node_idx * result.feat_dim..(node_idx + 1) * result.feat_dim]
            .iter()
            .enumerate()
        {
            // Bit for bit: features travel as f64, and f32 → f64 is exact.
            assert_eq!(
                feats[feat_idx].to_bits(),
                f64::from(orig).to_bits(),
                "feature [{node_idx},{feat_idx}]: got {}, expected {orig}",
                feats[feat_idx]
            );
        }
    }
    Ok(())
}

#[test]
fn csbm_rejects_nan_d() {
    assert!(generate_csbm(&CsbmConfig {
        n_nodes: 10,
        avg_degree: f64::NAN,
        feat_dim: 4,
        seed: Some(1),
        ..CsbmConfig::default()
    })
    .is_err());
}

#[test]
fn csbm_rejects_inf_d() {
    assert!(generate_csbm(&CsbmConfig {
        n_nodes: 10,
        avg_degree: f64::INFINITY,
        feat_dim: 4,
        seed: Some(1),
        ..CsbmConfig::default()
    })
    .is_err());
}

#[test]
fn csbm_rejects_nan_mu() {
    assert!(generate_csbm(&CsbmConfig {
        n_nodes: 10,
        avg_degree: 3.0,
        feat_dim: 4,
        mu: f64::NAN,
        seed: Some(1),
        ..CsbmConfig::default()
    })
    .is_err());
}

#[test]
fn csbm_rejects_nan_class_weight() {
    assert!(generate_csbm(&CsbmConfig {
        n_nodes: 10,
        avg_degree: 3.0,
        feat_dim: 4,
        class_weights: Some(&[f64::NAN, 1.0]),
        seed: Some(1),
        ..CsbmConfig::default()
    })
    .is_err());
}

#[test]
fn csbm_rejects_inf_class_weight() {
    assert!(generate_csbm(&CsbmConfig {
        n_nodes: 10,
        avg_degree: 3.0,
        feat_dim: 4,
        class_weights: Some(&[f64::INFINITY, 0.0]),
        seed: Some(1),
        ..CsbmConfig::default()
    })
    .is_err());
}

#[test]
fn sbm_rejects_nan_theta_exponent() {
    assert!(generate_sbm_core(10, 2, 0.5, 0.1, Some(f64::NAN), Some(1)).is_err());
}

#[test]
fn csbm_rejects_nan_theta_exponent() {
    assert!(generate_csbm(&CsbmConfig {
        n_nodes: 10,
        avg_degree: 3.0,
        feat_dim: 4,
        theta_exponent: Some(f64::NAN),
        seed: Some(1),
        ..CsbmConfig::default()
    })
    .is_err());
}

// generate_ba_core tests

#[test]
fn ba_basic_growth() -> Result<(), Box<dyn std::error::Error>> {
    let result = generate_ba_core(100, 2, 2, 5, Some(42))?;
    assert_eq!(result.n_nodes, 100);
    // Initial clique (m0=2): 1 edge. Then 98 new nodes × 2 edges each = 197 total.
    assert_eq!(result.canonical_edges.len(), 197);
    for &(src, dst) in &result.canonical_edges {
        assert!(src >= 0 && dst >= 0);
        assert!(
            usize::try_from(src).unwrap_or(usize::MAX) < 100
                && usize::try_from(dst).unwrap_or(usize::MAX) < 100
        );
        assert!(src < dst, "edges must be canonical (src < dst)");
    }
    Ok(())
}

#[test]
fn ba_reproducible() -> Result<(), Box<dyn std::error::Error>> {
    let r1 = generate_ba_core(50, 2, 2, 3, Some(7))?;
    let r2 = generate_ba_core(50, 2, 2, 3, Some(7))?;
    assert_eq!(r1.canonical_edges, r2.canonical_edges);
    assert_eq!(r1.labels, r2.labels);
    Ok(())
}

#[test]
fn ba_rejects_m_zero() {
    assert!(generate_ba_core(10, 0, 0, 2, None).is_err());
}

#[test]
fn ba_rejects_m0_less_than_m() {
    assert!(generate_ba_core(10, 3, 2, 2, None).is_err());
}

#[test]
fn ba_rejects_m0_ge_n_nodes() {
    assert!(generate_ba_core(5, 2, 5, 2, None).is_err());
}

#[test]
fn ba_sequential_labels() -> Result<(), Box<dyn std::error::Error>> {
    let result = generate_ba_core(10, 1, 1, 2, Some(0))?;
    // K=2, N=10: first 5 nodes → community 0, last 5 → community 1
    assert_eq!(result.labels[0], 0);
    assert_eq!(result.labels[9], 1);
    Ok(())
}

#[test]
fn ba_all_new_nodes_get_edges() -> Result<(), Box<dyn std::error::Error>> {
    let result = generate_ba_core(20, 2, 2, 1, Some(1))?;
    // Every node v >= m0=2 must appear in at least one edge.
    let mut appears = [false; 20];
    for &(src, dst) in &result.canonical_edges {
        appears[usize::try_from(src).unwrap_or(usize::MAX)] = true;
        appears[usize::try_from(dst).unwrap_or(usize::MAX)] = true;
    }
    for (v, &appeared) in appears.iter().enumerate() {
        assert!(appeared, "node {v} has no edges");
    }
    Ok(())
}

#[test]
fn ba_m1_grows_a_spanning_tree() -> Result<(), Box<dyn std::error::Error>> {
    // m = m0 = 1: the one-node seed has no edge, so node 1 must attach to node 0
    // or node 0 is never drawn and stays isolated. Each later node adds one edge,
    // so the n − 1 edges must form a single tree covering every node.
    for seed in 0..5 {
        let result = generate_ba_core(50, 1, 1, 1, Some(seed))?;
        assert_eq!(result.canonical_edges.len(), 49, "seed {seed}");
        let mut degree = [0usize; 50];
        for &(src, dst) in &result.canonical_edges {
            degree[usize::try_from(src)?] += 1;
            degree[usize::try_from(dst)?] += 1;
        }
        assert!(
            degree.iter().all(|&d| d >= 1),
            "seed {seed}: isolated node, degrees {degree:?}"
        );
        let graph = plekton::sbm_result_to_graph_output_v2(&result, None);
        assert_eq!(graph.metadata.n_components, Some(1), "seed {seed}");
    }
    Ok(())
}

#[test]
fn validate_survives_invalid_json() {
    let warnings = validate_config_warn("not json at all");
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("Could not pre-validate"));
}

#[test]
fn validate_warns_low_avg_degree() {
    let json = r#"{"model_type":"sbm","parameters":{"n_nodes":100,"n_communities":3,"homophily":0.8,"avg_degree":0.5}}"#;
    let warnings = validate_config_warn(json);
    assert!(
        warnings.iter().any(|w| w.contains("avg_degree")),
        "{warnings:?}"
    );
}

#[test]
fn validate_warns_near_random_homophily() {
    let json = r#"{"model_type":"sbm","parameters":{"n_nodes":100,"n_communities":3,"homophily":0.51,"avg_degree":5.0}}"#;
    let warnings = validate_config_warn(json);
    assert!(
        warnings.iter().any(|w| w.contains("homophily")),
        "{warnings:?}"
    );
}

#[test]
fn validate_warns_blocks_too_small() {
    let json = r#"{"model_type":"sbm","parameters":{"n_nodes":8,"n_communities":4,"homophily":0.8,"avg_degree":3.0}}"#;
    let warnings = validate_config_warn(json);
    assert!(
        warnings.iter().any(|w| w.contains("blocks too small")),
        "{warnings:?}"
    );
}

#[test]
fn validate_warns_csbm_noise_features() {
    let json = r#"{"model_type":"csbm","parameters":{"n_nodes":200,"n_communities":3,"homophily":0.8,"avg_degree":5.0,"features_dim":4,"mu":0.3}}"#;
    let warnings = validate_config_warn(json);
    assert!(warnings.iter().any(|w| w.contains("noise")), "{warnings:?}");
}

#[test]
fn validate_ba_skips_homophily_and_avgdegree_checks() {
    let json = r#"{"model_type":"ba","parameters":{"n_nodes":100,"n_communities":3,"homophily":0.5,"avg_degree":0.0,"m":2}}"#;
    let warnings = validate_config_warn(json);
    // BA ignores avg_degree and homophily — no false positives
    assert!(
        !warnings.iter().any(|w| w.contains("avg_degree")),
        "{warnings:?}"
    );
    assert!(
        !warnings.iter().any(|w| w.contains("homophily")),
        "{warnings:?}"
    );
}

#[test]
fn validate_warns_very_small_graph() {
    let json = r#"{"model_type":"sbm","parameters":{"n_nodes":5,"n_communities":2,"homophily":0.8,"avg_degree":2.0}}"#;
    let warnings = validate_config_warn(json);
    assert!(
        warnings.iter().any(|w| w.contains("very small")),
        "{warnings:?}"
    );
}

#[test]
fn validate_no_small_graph_warning_at_ten() {
    let json = r#"{"model_type":"sbm","parameters":{"n_nodes":10,"n_communities":2,"homophily":0.8,"avg_degree":3.0}}"#;
    let warnings = validate_config_warn(json);
    assert!(
        !warnings.iter().any(|w| w.contains("very small")),
        "{warnings:?}"
    );
}

#[test]
fn validate_warns_csbm_large_mu() {
    let json = r#"{"model_type":"csbm","parameters":{"n_nodes":500,"n_communities":3,"homophily":0.8,"avg_degree":5.0,"features_dim":16,"mu":15.0}}"#;
    let warnings = validate_config_warn(json);
    assert!(
        warnings.iter().any(|w| w.contains("trivial")),
        "{warnings:?}"
    );
}

#[test]
fn validate_warns_feat_dim_exceeds_n_nodes() {
    let json = r#"{"model_type":"csbm","parameters":{"n_nodes":50,"n_communities":3,"homophily":0.8,"avg_degree":5.0,"features_dim":100,"mu":1.0}}"#;
    let warnings = validate_config_warn(json);
    assert!(
        warnings.iter().any(|w| w.contains("feat_dim")),
        "{warnings:?}"
    );
}

#[test]
fn validate_warns_theta_near_phase_transition() {
    let json = r#"{"model_type":"sbm","parameters":{"n_nodes":200,"n_communities":3,"homophily":0.8,"avg_degree":5.0,"theta_exponent":2.05}}"#;
    let warnings = validate_config_warn(json);
    assert!(
        warnings.iter().any(|w| w.contains("phase transition")),
        "{warnings:?}"
    );
}

#[test]
fn validate_no_theta_warning_outside_transition() {
    let json = r#"{"model_type":"sbm","parameters":{"n_nodes":200,"n_communities":3,"homophily":0.8,"avg_degree":5.0,"theta_exponent":2.5}}"#;
    let warnings = validate_config_warn(json);
    assert!(
        !warnings.iter().any(|w| w.contains("phase transition")),
        "{warnings:?}"
    );
}

// ─── BA does not carry block-model parameters ────────────────────────────────
//
// `homophily` and `avg_degree` describe a block model: BA's edges come from
// preferential attachment and its degree distribution is set by `m`. The
// validator already skipped both for `ba`, but the deserializer still demanded
// them, so a BA user had to invent values their model ignores. These pin the
// asymmetry so it cannot silently return.

#[test]
fn ba_config_omits_block_model_parameters() {
    let json = r#"{"model_type":"ba","seed":7,"parameters":{"n_nodes":120,"n_communities":3,"m":3,"m0":3}}"#;
    let Ok(graph) = generate_from_config_native(json) else {
        panic!("BA must generate without homophily/avg_degree");
    };
    assert!(
        graph.contains("\"nodes\""),
        "expected a graph document, got: {}",
        &graph[..graph.len().min(120)]
    );
}

#[test]
fn ba_config_without_block_params_pre_validates() {
    let json = r#"{"model_type":"ba","parameters":{"n_nodes":120,"n_communities":3,"m":3,"m0":3}}"#;
    let warnings = validate_config_warn(json);
    assert!(
        !warnings
            .iter()
            .any(|w| w.contains("Could not pre-validate")),
        "BA config without homophily/avg_degree must parse: {warnings:?}"
    );
}

/// Mean degree of a cSBM without features to speak of.
fn csbm_mean_degree(
    n_nodes: usize,
    n_communities: usize,
    homophily: f64,
    seed: u64,
) -> Result<f64, SynthGraphError> {
    let graph = generate_csbm(&CsbmConfig {
        n_nodes,
        n_communities,
        homophily,
        avg_degree: 10.0,
        feat_dim: 1,
        seed: Some(seed),
        ..CsbmConfig::default()
    })?;
    let edges = plekton_metrics::count_to_f64(graph.canonical_edges.len());
    Ok(2.0 * edges / plekton_metrics::count_to_f64(n_nodes))
}

#[test]
fn one_community_still_reaches_the_average_degree() -> Result<(), Box<dyn std::error::Error>> {
    // The share `1 - homophily` of the edges had no pair to go to and was dropped: 7.1 for 10.
    let degree = csbm_mean_degree(2000, 1, 0.7, 1)?;
    assert!((degree - 10.0).abs() < 0.5, "{degree}");

    // Communities of one node: the other side is the empty one.
    let mut total = 0.0;
    for seed in 0..40 {
        total += csbm_mean_degree(50, 50, 0.7, seed)?;
    }
    assert!((total / 40.0 - 10.0).abs() < 0.5, "{}", total / 40.0);

    let sbm = r#"{"model_type":"sbm","seed":1,"parameters":{"n_nodes":2000,"n_communities":1,"homophily":0.7,"avg_degree":10.0}}"#;
    let graph: serde_json::Value = serde_json::from_str(&generate_from_config_native(sbm)?)?;
    let edges = graph["edges"].as_array().ok_or("no edges")?.len();
    assert!((9_500..10_500).contains(&edges), "{edges}");
    Ok(())
}

#[test]
fn an_unreachable_average_degree_is_refused_with_its_limit() {
    // 100 communities of 10 nodes: 20 asked for gave 10.9 without a word.
    let config = |avg_degree| CsbmConfig {
        n_nodes: 1000,
        n_communities: 100,
        homophily: 0.9,
        avg_degree,
        feat_dim: 1,
        seed: Some(1),
        ..CsbmConfig::default()
    };
    let sbm = r#"{"model_type":"sbm","seed":1,"parameters":{"n_nodes":1000,"n_communities":100,"homophily":0.9,"avg_degree":20.0}}"#;
    for refusal in [
        generate_csbm(&config(20.0)).err(),
        generate_from_config_native(sbm).err(),
    ] {
        let Some(refusal) = refusal else {
            panic!("a degree of 20 needs a probability of 2");
        };
        let text = refusal.to_string();
        assert!(text.contains("avg_degree (20)"), "{text}");
        assert!(text.ends_with("avg_degree is 10"), "{text}");
    }
    let warnings = validate_config_warn(sbm);
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("avg_degree (20)") && w.contains("generation will refuse")),
        "{warnings:?}"
    );
    // At the limit every pair inside a community is an edge.
    assert!(generate_csbm(&config(10.0)).is_ok());
}

#[test]
fn the_degree_limit_holds_on_the_other_side_and_despite_rounding() {
    let config = |n_nodes, homophily, avg_degree| CsbmConfig {
        n_nodes,
        n_communities: 2,
        homophily,
        avg_degree,
        feat_dim: 1,
        seed: Some(1),
        ..CsbmConfig::default()
    };
    // Every edge crosses, and the other community has 10 nodes.
    let refusal = generate_csbm(&config(20, 0.0, 12.0)).err();
    let text = refusal.map(|e| e.to_string()).unwrap_or_default();
    assert!(text.ends_with("avg_degree is 10"), "{text}");
    // Exactly at the limit, where the probability rounds to a little more than 1.
    assert!(generate_csbm(&config(11, 0.6, 7.575_757_575_757_577)).is_ok());
    // A matrix replaces homophily and avg_degree, reachable or not.
    let matrix = [0.5, 0.1, 0.1, 0.5];
    let with_matrix = CsbmConfig {
        b_matrix: Some(&matrix),
        ..config(20, 0.9, 50.0)
    };
    assert!(generate_csbm(&with_matrix).is_ok());
}

#[test]
fn complete_blocks_at_the_limit_are_accepted() -> Result<(), Box<dyn std::error::Error>> {
    let graph = generate_csbm(&CsbmConfig {
        n_nodes: 10,
        n_communities: 2,
        homophily: 1.0,
        avg_degree: 4.0,
        feat_dim: 1,
        seed: Some(1),
        ..CsbmConfig::default()
    })?;
    assert_eq!(graph.canonical_edges.len(), 20);
    Ok(())
}

#[test]
fn block_sizes_that_do_not_add_up_are_named() {
    let json = r#"{"model_type":"sbm","parameters":{"n_nodes":20,"n_communities":2,"homophily":0.7,"avg_degree":3.0,"block_sizes":[5,5]}}"#;
    let Err(refusal) = generate_from_config_native(json) else {
        panic!("10 nodes in blocks out of 20");
    };
    assert!(refusal.to_string().contains("sum to 10"), "{refusal}");
}

#[test]
fn a_parameter_the_model_ignores_is_refused() -> Result<(), Box<dyn std::error::Error>> {
    let with = |model: &str, key: &str, value: &str| {
        format!(
            r#"{{"model_type":"{model}","seed":1,"parameters":{{"n_nodes":40,"n_communities":2,"homophily":0.8,"avg_degree":3.0,"{key}":{value}}}}}"#
        )
    };
    for (model, key, value) in [
        ("sbm", "ensure_connected", "true"),
        ("sbm", "features_dim", "8"),
        ("sbm", "mu", "3.0"),
        ("sbm", "feature_dist", "\"nonsense\""),
        ("sbm", "feat_noise_ratio", "0.5"),
        ("sbm", "m", "3"),
        ("sbm", "m0", "3"),
        ("csbm", "m", "3"),
        ("ba", "mu", "3.0"),
        ("ba", "ensure_connected", "true"),
        ("ba", "theta_exponent", "2.5"),
        ("ba", "b_matrix", "[0.1,0.1,0.1,0.1]"),
        ("ba", "block_sizes", "[20,20]"),
        ("ba", "theta", "[1.0]"),
    ] {
        let json = with(model, key, value);
        let Err(refusal) = generate_from_config_native(&json) else {
            panic!("{model} accepted {key}, which it never reads");
        };
        let named = format!("model_type '{model}' does not use {key};");
        assert!(refusal.to_string().contains(&named), "{refusal}");
        let warnings = validate_config_warn(&json);
        assert!(warnings.iter().any(|w| w.contains(&named)), "{warnings:?}");
    }
    // `null` and `false` ask for nothing.
    for (key, value) in [("mu", "null"), ("m", "null"), ("ensure_connected", "false")] {
        generate_from_config_native(&with("sbm", key, value))?;
    }
    Ok(())
}

#[test]
fn block_models_still_require_their_own_parameters() {
    // The relaxation must not weaken the block models: n_communities is genuinely
    // used by every model (BA included, for community labels), so it stays required.
    let json =
        r#"{"model_type":"sbm","parameters":{"n_nodes":100,"homophily":0.8,"avg_degree":5.0}}"#;
    let warnings = validate_config_warn(json);
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("Could not pre-validate")),
        "a config missing n_communities must still fail to parse: {warnings:?}"
    );
}

#[test]
fn dcsbm_dyadic_large_scale_is_canonical_unique_and_on_target(
) -> Result<(), Box<dyn std::error::Error>> {
    // N = 20_000, K = 5, heavy-tailed gamma = 2.5, target avg_degree ≈ 10, homophily ≈ 0.8.
    // Under the old O(N²) single-ceiling rejection sampler this took >1.5 s; dyadic bucketing
    // completes in milliseconds while preserving canonical uniqueness and expected degree.
    let n = 20_000;
    let k = 5;
    let p_in = 0.8 * 10.0 / 3_999.0;
    let p_out = 0.2 * 10.0 / 16_000.0;
    let r = generate_sbm_core(n, k, p_in, p_out, Some(2.5), Some(42))?;

    let mut unique = std::collections::HashSet::with_capacity(r.canonical_edges.len());
    for &(u, v) in &r.canonical_edges {
        assert!(
            u >= 0 && v > u && usize::try_from(v)? < n,
            "non-canonical edge ({u}, {v})"
        );
        assert!(unique.insert((u, v)), "duplicate edge ({u}, {v})");
    }
    let avg_deg =
        2.0 * f64::from(u32::try_from(r.canonical_edges.len())?) / f64::from(u32::try_from(n)?);
    assert!(
        (avg_deg - 10.0).abs() < 1.5,
        "DC-SBM avg_degree={avg_deg:.2} drifted far from 10.0"
    );
    let effective_h = r.effective_h.ok_or("a graph with edges has a homophily")?;
    assert!(
        (effective_h - 0.8).abs() < 0.05,
        "DC-SBM homophily={effective_h:.3} drifted far from 0.8"
    );
    Ok(())
}

#[test]
fn config_sbm_rejects_invalid_homophily_and_avg_degree() {
    let bad_h = r#"{"model_type":"sbm","parameters":{"n_nodes":20,"n_communities":2,"homophily":-0.5,"avg_degree":4.0}}"#;
    assert!(generate_from_config_native(bad_h).is_err());

    let bad_deg = r#"{"model_type":"sbm","parameters":{"n_nodes":20,"n_communities":2,"homophily":0.8,"avg_degree":-2.0}}"#;
    assert!(generate_from_config_native(bad_deg).is_err());

    let bad_sizes = r#"{"model_type":"sbm","parameters":{"n_nodes":20,"n_communities":2,"homophily":0.8,"avg_degree":4.0,"block_sizes":[5,5,10]}}"#;
    assert!(generate_from_config_native(bad_sizes).is_err());
}

#[test]
fn config_csbm_forwards_b_matrix_and_rejects_unsupported_fit_fields() {
    let with_theta = r#"{"model_type":"csbm","parameters":{"n_nodes":10,"n_communities":2,"homophily":0.8,"avg_degree":3.0,"theta":[1,1,1,1,1,1,1,1,1,1]}}"#;
    assert!(generate_from_config_native(with_theta).is_err());

    let with_sizes = r#"{"model_type":"csbm","parameters":{"n_nodes":10,"n_communities":2,"homophily":0.8,"avg_degree":3.0,"block_sizes":[4,6]}}"#;
    assert!(generate_from_config_native(with_sizes).is_err());

    let with_bad_b = r#"{"model_type":"csbm","parameters":{"n_nodes":10,"n_communities":2,"homophily":0.8,"avg_degree":3.0,"b_matrix":[0.5,0.1,0.9,0.5]}}"#;
    assert!(generate_from_config_native(with_bad_b).is_err());
}

#[test]
fn csbm_rejects_asymmetric_covariance_and_handles_unnormalized_weight_sum() {
    let asym_cov = [1.0, 0.2, 0.8, 1.0];
    let err = generate_csbm(&CsbmConfig {
        n_nodes: 20,
        n_communities: 2,
        feat_dim: 2,
        covariance: Some(&asym_cov),
        seed: Some(1),
        ..CsbmConfig::default()
    });
    assert!(err.is_err());

    // Weight sum within 1e-6 tolerance must not underflow/panic on large n_nodes.
    let weights = [0.5 + 4e-7, 0.5 + 4e-7];
    let ok = generate_csbm(&CsbmConfig {
        n_nodes: 2_000,
        n_communities: 2,
        avg_degree: 0.0,
        feat_dim: 1,
        class_weights: Some(&weights),
        seed: Some(1),
        ..CsbmConfig::default()
    });
    assert!(ok.is_ok());
}

#[test]
fn mixing_zero_mean_degree_produces_no_edges() -> Result<(), Box<dyn std::error::Error>> {
    let req = plekton::MixingRequest {
        nodes: 12,
        seed: Some(42),
        mean_degree: Some(0.0),
        ..plekton::MixingRequest::default()
    };
    let g = plekton::generate_mixing_graph(&req)?;
    assert_eq!(g.edges, [] as [(usize, usize); 0]);
    Ok(())
}

#[test]
fn csbm_cholesky_valid_non_pd_and_overflow_guards() -> Result<(), Box<dyn std::error::Error>> {
    // Valid 2x2 positive-definite covariance succeeds and yields finite features.
    let pd = [1.0, 0.5, 0.5, 1.0];
    let ok = generate_csbm(&CsbmConfig {
        n_nodes: 20,
        n_communities: 2,
        feat_dim: 2,
        covariance: Some(&pd),
        seed: Some(7),
        ..CsbmConfig::default()
    })?;
    assert!(ok.x_flat.iter().all(|v| v.is_finite()));

    // Overflowing Cholesky pivot (previously bypassed <= 0.0 as NaN) is refused.
    let bad_cov = [1e-300, 0.0, 1e200, 0.0, 1.0, 0.0, 1e200, 0.0, 1.0];
    assert!(generate_csbm(&CsbmConfig {
        n_nodes: 4,
        n_communities: 2,
        avg_degree: 1.0,
        feat_dim: 3,
        covariance: Some(&bad_cov),
        seed: Some(1),
        ..CsbmConfig::default()
    })
    .is_err());

    // Feature f32 overflow is refused rather than silently zeroed.
    let centroids = [10.0, 10.0];
    assert!(generate_csbm(&CsbmConfig {
        n_nodes: 4,
        n_communities: 2,
        avg_degree: 1.0,
        feat_dim: 1,
        mu: 1e38,
        centroids_override: Some(&centroids),
        seed: Some(1),
        ..CsbmConfig::default()
    })
    .is_err());
    Ok(())
}

#[test]
fn dc_sbm_supplied_theta_handles_extreme_scales() -> Result<(), Box<dyn std::error::Error>> {
    let huge = [f64::MAX, f64::MAX, 1.0, 1.0];
    let g = plekton::generate_sbm_from_fit(
        4,
        &plekton::SbmFit {
            assignment: plekton::BlockAssignment::Sizes(&[2, 2]),
            connection: plekton::BlockConnection::Uniform {
                p_in: 1.0,
                p_out: 0.0,
            },
            degree_correction: plekton::DegreeCorrection::Supplied(&huge),
        },
        Some(1),
    )?;
    // Both blocks have p_in = 1.0 and equal positive weights, so both intra-block edges exist.
    assert_eq!(g.canonical_edges, vec![(0, 1), (2, 3)]);
    Ok(())
}

#[test]
fn mixing_rejects_nan_strength_and_unmatched_directed_matrix() {
    use std::collections::BTreeMap;

    let mut attrs = BTreeMap::new();
    attrs.insert("a".to_owned(), vec!["x".to_owned(); 10]);
    let mut same = BTreeMap::new();
    same.insert("a".to_owned(), f64::NAN);
    let req = plekton::MixingRequest {
        nodes: 10,
        mean_degree: Some(2.0),
        attributes: attrs.clone(),
        strength: Some(plekton::StrengthSpec {
            mean: 0.5,
            spread: 0.0,
            same,
        }),
        seed: Some(1),
        ..plekton::MixingRequest::default()
    };
    assert!(plekton::generate_mixing_graph(&req).is_err());

    let mut row = BTreeMap::new();
    row.insert("other".to_owned(), 1.0);
    let mut mat = BTreeMap::new();
    mat.insert("unknown".to_owned(), row);
    let mut mixing = BTreeMap::new();
    mixing.insert(
        "a".to_owned(),
        plekton::MixingTarget {
            within: None,
            matrix: Some(mat),
        },
    );
    let req2 = plekton::MixingRequest {
        nodes: 10,
        directed: true,
        mean_degree: Some(2.0),
        attributes: attrs,
        mixing,
        seed: Some(1),
        ..plekton::MixingRequest::default()
    };
    assert!(plekton::generate_mixing_graph(&req2).is_err());
}

#[test]
fn arrays_to_graph_output_refuses_non_canonical_edges_and_nan_features() {
    let undirected = |edges: &[(i64, i64)], x: Option<(&[f64], usize)>| {
        plekton::arrays_to_graph_output_v2(2, edges, Some(&[0, 1]), x, None, false, None)
    };
    assert!(undirected(&[(0, 0)], None).is_err());
    assert!(undirected(&[(1, 0)], None).is_err());
    assert!(undirected(&[(0, 1), (0, 1)], None).is_err());
    assert!(undirected(&[(0, 1)], Some((&[f64::NAN, 1.0], 1))).is_err());
}

#[test]
fn legacy_sbm_classique_model_type_is_rejected() {
    let legacy = r#"{"model_type":"sbm_classique","parameters":{"n_nodes":20,"n_communities":2,"homophily":0.8,"avg_degree":4.0}}"#;
    let warnings = plekton::validate_config_warn(legacy);
    assert!(warnings.iter().any(|w| w.contains("unknown model_type")));
    assert!(plekton::generate_from_config_native(legacy).is_err());
}

#[test]
fn config_with_an_unknown_key_is_refused() -> Result<(), Box<dyn std::error::Error>> {
    // A misspelt key used to be ignored, leaving the default average degree of 1.
    let typo = r#"{"model_type":"sbm","seed":1,"parameters":{"n_nodes":50,"n_communities":2,"avg_degre":10.0}}"#;
    let err = plekton::generate_from_config_native(typo)
        .err()
        .ok_or("expected an error")?;
    assert!(
        err.to_string().contains("avg_degre"),
        "unexpected error: {err}"
    );
    let top = r#"{"model_type":"sbm","sed":1,"parameters":{"n_nodes":50,"n_communities":2}}"#;
    assert!(plekton::generate_from_config_native(top).is_err());
    Ok(())
}

#[test]
fn oversized_features_are_refused_before_their_centroids() {
    // The centroids were allocated first: 80 GB here.
    let Err(refusal) = generate_csbm(&CsbmConfig {
        n_nodes: 2,
        n_communities: 1,
        avg_degree: 0.0,
        feat_dim: 10_000_000_000,
        seed: Some(1),
        ..CsbmConfig::default()
    }) else {
        panic!("2e10 feature values must be refused");
    };
    assert!(
        refusal.to_string().contains("MAX_FEATURE_FLOATS"),
        "{refusal}"
    );
}

/// Every generator refuses a node count, a step count or an edge budget far too
/// large to build, with a typed error and before allocating anything (these
/// sizes used to abort the process, or panic on `capacity overflow`).
#[test]
fn oversized_requests_are_refused_before_allocating() {
    let too_many = MAX_NODES + 1;
    let refused = |result: Result<(), SynthGraphError>, needle: &str| match result {
        Err(SynthGraphError::InvalidParameter(msg)) => assert!(msg.contains(needle), "{msg}"),
        other => panic!("expected an InvalidParameter naming {needle}, got {other:?}"),
    };
    refused(
        generate_bter_core(&[(0, 1 << 61)], &[], Some(1)).map(drop),
        "MAX_NODES",
    );
    refused(
        generate_hyperbolic_core(too_many, 1e-20, 2.5, 0.5, Some(1)).map(drop),
        "MAX_NODES",
    );
    refused(
        generate_agm_core(too_many, &[vec![(0, 1.0), (1, 1.0)]], 0.0, Some(1)).map(drop),
        "MAX_NODES",
    );
    refused(
        generate_overlapping_sbm_core(too_many, 2, 1.0, 1e-30, 0.0, Some(1)).map(drop),
        "MAX_NODES",
    );
    refused(
        generate_sbm_core(too_many, 2, 0.0, 0.0, None, Some(1)).map(drop),
        "MAX_NODES",
    );
    refused(
        generate_csbm(&CsbmConfig {
            n_nodes: too_many,
            n_communities: 2,
            seed: Some(1),
            ..CsbmConfig::default()
        })
        .map(drop),
        "MAX_NODES",
    );
    refused(
        generate_ba_core(too_many, 1, 1, 1, Some(1)).map(drop),
        "MAX_NODES",
    );
    refused(
        generate_mixing_graph(&MixingRequest {
            nodes: too_many,
            mean_degree: Some(1.0),
            seed: Some(1),
            ..MixingRequest::default()
        })
        .map(drop),
        "MAX_NODES",
    );
    refused(
        generate_temporal_events_core(
            too_many,
            1,
            1.0,
            1e-30,
            0.5,
            0.0,
            None,
            None,
            false,
            Some(1),
        )
        .map(drop),
        "MAX_NODES",
    );
    refused(
        generate_coupled_signals_core(
            10,
            &[(0, 1)],
            None,
            false,
            1 << 50,
            1,
            0.1,
            0.5,
            1.0,
            Some(1),
        )
        .map(drop),
        "MAX_NODES",
    );
    refused(
        generate_temporal_snapshots_core(10, 1, MAX_SNAPSHOTS + 1, 0.1, 0.1, 0.5, 0.0, Some(1))
            .map(drop),
        "MAX_SNAPSHOTS",
    );
    // 4000 nodes, p_in = 1 for three steps: ~24 M stored edges.
    refused(
        generate_temporal_snapshots_core(4000, 1, 3, 1.0, 0.0, 0.5, 0.0, Some(1)).map(drop),
        "MAX_TEMPORAL_EVENTS",
    );
    // [19999] * 20000 asks for 2e8 edges.
    refused(
        configuration_model_simple(&vec![19_999; 20_000], Some(0), Some(1)).map(drop),
        "MAX_CONFIGURATION_EDGES",
    );
}
