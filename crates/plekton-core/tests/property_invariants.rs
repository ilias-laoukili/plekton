// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! Deterministic property-based stress tests over pathological and randomised graphs.
//!
//! Exercises zero-panic, exact-degree, simplicity, Erdős–Gallai ↔ Havel–Hakimi
//! equivalence, and lossless JSON v2 round-trip invariants across hundreds of
//! seeded instances without introducing external fuzzing dependencies.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::HashSet;

use plekton::{
    arrays_to_graph_output_v2, configuration_model_simple, generate_agm_core, generate_ba_core,
    generate_bter_core, generate_hyperbolic_core, generate_sbm_core, is_graphical,
    rewire_degree_preserving, GraphOutput,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn assert_simple_canonical(n_nodes: usize, edges: &[(usize, usize)]) {
    let mut seen: HashSet<(usize, usize)> = HashSet::with_capacity(edges.len());
    for &(u, v) in edges {
        assert!(u < v, "edge ({u}, {v}) is not canonical (u < v)");
        assert!(v < n_nodes, "edge ({u}, {v}) exceeds n_nodes={n_nodes}");
        assert!(seen.insert((u, v)), "duplicate edge ({u}, {v})");
    }
}

fn degree_sequence(n_nodes: usize, edges: &[(usize, usize)]) -> Vec<usize> {
    let mut deg = vec![0usize; n_nodes];
    for &(u, v) in edges {
        deg[u] += 1;
        deg[v] += 1;
    }
    deg
}

#[test]
fn property_erdos_gallai_iff_havel_hakimi_across_random_sequences() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x5EED_0001);
    for _case in 0..300 {
        let n = rng.gen_range(0..=32);
        let degs: Vec<usize> = (0..n).map(|_| rng.gen_range(0..=n.min(12))).collect();
        let graphical = is_graphical(&degs);
        let realised = configuration_model_simple(&degs, Some(3 * n), Some(rng.gen()));
        assert_eq!(
            graphical,
            realised.is_ok(),
            "Erdős–Gallai ({graphical}) disagreed with Havel–Hakimi on {degs:?}"
        );
        if let Ok(edges) = realised {
            assert_simple_canonical(n, &edges);
            assert_eq!(degree_sequence(n, &edges), degs);
        }
    }
}

#[test]
fn property_rewiring_preserves_degrees_and_simplicity_across_random_graphs() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x5EED_0002);
    for case in 0..100 {
        let n = rng.gen_range(2..=40);
        let k = rng.gen_range(1..=4).min(n);
        let p_in = rng.gen_range(0.05..=0.7);
        let p_out = rng.gen_range(0.0..=0.2);
        let sbm = generate_sbm_core(n, k, p_in, p_out, None, Some(case)).unwrap();
        let edges: Vec<(usize, usize)> = sbm
            .canonical_edges
            .iter()
            .map(|&(u, v)| (usize::try_from(u).unwrap(), usize::try_from(v).unwrap()))
            .collect();
        assert_simple_canonical(n, &edges);
        let orig_deg = degree_sequence(n, &edges);

        let rewired = rewire_degree_preserving(n, &edges, Some(50), Some(1000 + case)).unwrap();
        assert_simple_canonical(n, &rewired);
        assert_eq!(degree_sequence(n, &rewired), orig_deg);
    }
}

#[test]
fn property_all_generators_emit_simple_canonical_graphs_across_edge_cases() {
    for seed in 0..20 {
        let ba = generate_ba_core(25, 2, 3, 2, Some(seed)).unwrap();
        let ba_edges: Vec<(usize, usize)> = ba
            .canonical_edges
            .iter()
            .map(|&(u, v)| (usize::try_from(u).unwrap(), usize::try_from(v).unwrap()))
            .collect();
        assert_simple_canonical(ba.n_nodes, &ba_edges);

        let hyp = generate_hyperbolic_core(40, 4.0, 2.7, 0.4, Some(seed)).unwrap();
        assert_simple_canonical(hyp.n_nodes, &hyp.edges);

        let deg_hist = vec![(2usize, 15usize), (4, 10), (6, 5)];
        let cc_by_deg = vec![(2usize, 0.3), (4, 0.4), (6, 0.25)];
        let bter = generate_bter_core(&deg_hist, &cc_by_deg, Some(seed)).unwrap();
        assert_simple_canonical(bter.n_nodes, &bter.edges);

        let comms = vec![
            (0..12).map(|u| (u, 0.6)).collect::<Vec<_>>(),
            (8..20).map(|u| (u, 0.6)).collect::<Vec<_>>(),
        ];
        let agm = generate_agm_core(20, &comms, 0.01, Some(seed)).unwrap();
        assert_simple_canonical(agm.n_nodes, &agm.edges);
    }
}

#[test]
fn property_json_v2_roundtrip_is_lossless_on_pathological_weights_and_sizes() {
    type Case = (usize, Vec<(i64, i64)>, Option<Vec<f64>>);
    let cases: Vec<Case> = vec![
        (0, vec![], None),
        (1, vec![], None),
        (4, vec![], None),
        (
            4,
            vec![(0, 1), (1, 2), (2, 3)],
            Some(vec![1e-12, 1.0, 1e12]),
        ),
    ];

    for (n_nodes, edges, weights) in cases {
        let doc = arrays_to_graph_output_v2(
            n_nodes,
            &edges,
            None,
            None,
            weights.as_deref(),
            false,
            Some(42),
        )
        .unwrap();
        let raw = serde_json::to_string(&doc).unwrap();
        let parsed: GraphOutput = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed.metadata.n_nodes, n_nodes);
        assert_eq!(parsed.edges.len(), edges.len());
        if let Some(ref ws) = weights {
            let parsed_w: Vec<f64> = parsed
                .edges
                .iter()
                .map(|e| e.weight.expect("weight present"))
                .collect();
            assert_eq!(parsed_w, *ws);
        }
    }
}

#[test]
fn audit_regressions_budgets_hawkes_welford_mixing_hyperbolic_and_config() {
    use plekton::{
        fit_hawkes_params_core, fit_hawkes_params_undirected_core, generate_coupled_signals_core,
        generate_from_config_native, generate_mixing_graph_json, null_distribution,
        rewire_degree_preserving_batch, summarise_null_samples, NullMetric,
    };

    // #2: n_nodes = 0 with huge n_steps must be rejected, not OOM.
    assert!(
        generate_coupled_signals_core(0, &[], None, false, 1 << 50, 1, 0.1, 0.5, 1.0, Some(1))
            .is_err()
    );
    assert!(fit_hawkes_params_core(usize::MAX, &[0, 0, 0, 0], &[0.0, 1.0, 2.0, 3.0], 4.0).is_err());
    assert!(rewire_degree_preserving_batch(usize::MAX, &[], 1, None, 1).is_err());
    assert!(
        null_distribution(usize::MAX, &[], None, NullMetric::Assortativity, 1, None, 1).is_err()
    );
    assert!(arrays_to_graph_output_v2(usize::MAX, &[], None, None, None, false, None).is_err());

    // #8: Unsorted or overflowing-span Hawkes timestamps are rejected.
    assert!(fit_hawkes_params_core(2, &[0, 0, 1, 1], &[10.0, 1.0, 2.0, 3.0], 10.0).is_err());
    assert!(fit_hawkes_params_undirected_core(
        2,
        &[(0, 1), (0, 1), (0, 1), (0, 1)],
        &[-1e308, 1e308, 1e308, 1e308],
        10.0,
    )
    .is_err());

    // Welford extreme finite values must never return std = Some(NaN).
    let summary = summarise_null_samples(Some(0.0), vec![Some(1e308), Some(-1e308)]);
    assert!(summary.std.is_none_or(f64::is_finite));

    // #7: mixing_graph 1e308 matrix entries must not overflow to NaN / 0 edges.
    let mix_req = r#"{
        "nodes": 4,
        "attributes": {"x": ["a", "a", "b", "b"]},
        "mean_degree": 1.0,
        "mixing": {"x": {"matrix": {"a": {"a": 1e308}, "b": {"b": 1e308}}}},
        "seed": 1
    }"#;
    let mix_out: serde_json::Value =
        serde_json::from_str(&generate_mixing_graph_json(mix_req).unwrap()).unwrap();
    assert_ne!(mix_out["edges"].as_array().unwrap().len(), 0);
    assert!(mix_out["mixing"]["x"]["target"].as_f64().is_some());

    // #14: hyperbolic rejects subnormal temperature and runs dyadic path cleanly for N > 4096.
    assert!(generate_hyperbolic_core(10, 4.0, 2.5, 1e-320, Some(1)).is_err());
    let big_hyp = generate_hyperbolic_core(5_000, 6.0, 2.7, 0.4, Some(42)).unwrap();
    assert_simple_canonical(big_hyp.n_nodes, &big_hyp.edges);
    let mean_deg = 2.0 * f64::from(u32::try_from(big_hyp.edges.len()).unwrap())
        / f64::from(u32::try_from(big_hyp.n_nodes).unwrap());
    assert!(
        (mean_deg - 6.0).abs() < 2.0,
        "dyadic hyperbolic mean_deg drifted: {mean_deg}"
    );

    // Config b_matrix overrides homophily/avg_degree on SBM path.
    let cfg = r#"{
        "model_type": "sbm",
        "seed": 7,
        "parameters": {
            "n_nodes": 20,
            "n_communities": 2,
            "b_matrix": [0.8, 0.1, 0.1, 0.8],
            "homophily": -1.0
        }
    }"#;
    assert!(generate_from_config_native(cfg).is_ok());
}
