// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! High-performance synthetic graph generation in pure Rust.
//!
//! Implements SBM, `O(N + E log N + K² log² N)` exact DC-SBM, cSBM,
//! Barabási–Albert, multi-attribute mixing graphs, BTER, hyperbolic S¹/ℍ²,
//! AGM / overlapping SBM, degree-preserving null models (configuration model,
//! Maslov–Sneppen rewiring, Rayon Monte Carlo), and temporal graph cores
//! (coupled signals, Perra ADN + Ogata Hawkes event streams, Markovian dynamic
//! SBM snapshots).
//!
//! Pure-Rust library — no Python or `NumPy` in the dependency tree.
//! Python bindings live in the sibling crate `plekton-python` (built by maturin).
//!
//! # Determinism
//!
//! Every generator draws from one `rand_chacha::ChaCha8Rng` stream, seeded with
//! `seed_from_u64(seed)` (OS entropy when the seed is `None`), and consumes it in
//! a fixed order — block-pair sampling is intentionally sequential. The same seed
//! therefore yields the same graph. `tests/determinism_golden.rs` pins the exact
//! output of SBM, DC-SBM, BA, cSBM, `mixing_graph`, BTER, hyperbolic, AGM,
//! configuration-model/rewiring, and temporal generators, and CI runs it on
//! Linux, macOS and Windows. `docs/models.md` ("Determinism") lists what it does
//! not cover: 32-bit targets, floating-point functions on untested platforms, and
//! other minor versions of `rand` / `rand_distr`.

// Every public item in this crate forms part of the generation API consumed by
// `plekton-python` and downstream Rust users, so all of it must be documented.
#![warn(missing_docs)]

mod error;
pub use error::SynthGraphError;

mod agm;
mod ba;
mod bter;
mod config;
mod csbm;
mod hyperbolic;
mod mixing;
mod null_models;
mod output;
mod sampling;
mod sbm;
mod temporal;
mod types;

pub use agm::{generate_agm_core, generate_overlapping_sbm_core, AgmResult, MAX_AGM_EDGES};
pub use ba::generate_ba_core;
pub use bter::{generate_bter_core, BterResult, MAX_BTER_EDGES};
pub use config::{
    generate_from_config_native, validate_config_warn, ConfigParameters, GenerationConfig,
};
pub use csbm::{generate_csbm, CsbmConfig};
pub use hyperbolic::{generate_hyperbolic_core, HyperbolicResult, MAX_HYPERBOLIC_EDGES};
pub use mixing::{
    generate_mixing_graph, generate_mixing_graph_json, AttributeReport, ClusteringReport,
    MixingGraph, MixingRequest, MixingTarget, StrengthSpec,
};
pub use null_models::{
    configuration_model_simple, is_graphical, null_distribution, rewire_degree_preserving,
    rewire_degree_preserving_batch, rewire_degree_preserving_batch_with_offset,
    summarise_null_samples, NullDistributionResult, NullMetric, DEFAULT_SWAP_MULTIPLIER,
    MAX_CONFIGURATION_EDGES, MAX_NULL_BATCH_EDGES,
};
pub use output::{
    arrays_to_graph_output_v2, collect_edge_weights, collect_node_features, collect_node_labels,
    csbm_result_to_graph_output_v2, sbm_result_to_graph_output_v2,
};
pub use sampling::{DegreeCorrection, MAX_NODES};
pub use sbm::{generate_sbm_core, generate_sbm_from_fit, BlockAssignment, BlockConnection, SbmFit};
pub use temporal::{
    fit_hawkes_params_core, fit_hawkes_params_undirected_core, generate_coupled_signals_core,
    generate_temporal_events_core, generate_temporal_events_with_sizes,
    generate_temporal_snapshots_core, generate_temporal_snapshots_with_sizes, CoupledSignalsResult,
    TemporalEventsResult, TemporalSnapshotsResult, MAX_SNAPSHOTS, MAX_TEMPORAL_EVENTS,
};
pub use types::{
    CsbmCoreResult, EdgeJson, GraphOutput, Metadata, NodeJson, SbmCoreResult, GRAPH_SCHEMA_ID,
    GRAPH_SCHEMA_V2_ID, PLEKTON_VERSION, RESERVED_METADATA_KEYS,
};
