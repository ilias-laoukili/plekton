// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ilias Laoukili
//! cSBM (contextual Stochastic Block Model) backbone generator — graph topology plus correlated node features.

use std::collections::HashSet;

use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Exp, Normal, Uniform};

use crate::{
    sampling::{
        block_edge_probs, check_size, compute_dc_theta, edge_homophily, seeded_rng,
        DegreeCorrection,
    },
    types::CsbmCoreResult,
    SynthGraphError,
};

/// Configuration for [`generate_csbm`].
///
/// Use struct-update syntax with [`CsbmConfig::default`] to override only the
/// parameters of interest:
///
/// ```
/// # fn main() -> Result<(), plekton::SynthGraphError> {
/// use plekton::{generate_csbm, CsbmConfig};
///
/// let graph = generate_csbm(&CsbmConfig {
///     n_nodes: 50,
///     n_communities: 2,
///     homophily: 0.8,
///     avg_degree: 6.0,
///     feat_dim: 8,
///     mu: 1.5,
///     seed: Some(42),
///     ..CsbmConfig::default()
/// })?;
/// assert_eq!(graph.n_nodes, 50);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct CsbmConfig<'a> {
    /// Total number of nodes (`> 0`).
    pub n_nodes: usize,
    /// Number of communities / blocks (`1..=n_nodes`).
    pub n_communities: usize,
    /// Target edge homophily in `[0, 1]`. Without effect when pairs exist on one side
    /// only (one community, or communities of one node).
    pub homophily: f64,
    /// Target average degree (`>= 0`, finite). Refused when the communities are too
    /// small to reach it.
    pub avg_degree: f64,
    /// Node feature dimension (`> 0`).
    pub feat_dim: usize,
    /// Class centroid separation scale `μ` (`>= 0`, finite).
    pub mu: f64,
    /// Feature noise distribution: `"gaussian"`, `"uniform"`, or `"laplacian"`.
    pub feature_dist: &'a str,
    /// Optional class proportions summing to `1.0` (even split when `None`).
    pub class_weights: Option<&'a [f64]>,
    /// Optional DC-SBM Pareto exponent `γ > 2` for heavy-tailed degrees.
    pub theta_exponent: Option<f64>,
    /// Triangle-closing probability per sampled edge in `[0, 1]`. It adds edges, so the
    /// mean degree exceeds `avg_degree`.
    pub p_triangle: f64,
    /// Per-node feature label-noise probability in `[0, 1]`.
    pub feat_noise_ratio: f64,
    /// When `true`, stitch disconnected components into a single component.
    pub ensure_connected: bool,
    /// Explicit intra-community edge probability (must be paired with `p_out_override`).
    pub p_in_override: Option<f64>,
    /// Explicit inter-community edge probability (must be paired with `p_in_override`).
    pub p_out_override: Option<f64>,
    /// Explicit symmetric `K × K` row-major block probability matrix overriding `p_in`/`p_out`.
    pub b_matrix: Option<&'a [f64]>,
    /// Optional explicit `K × feat_dim` row-major class centroids.
    pub centroids_override: Option<&'a [f64]>,
    /// Optional positive-definite `feat_dim × feat_dim` row-major noise covariance matrix.
    pub covariance: Option<&'a [f64]>,
    /// Optional deterministic PRNG seed (`None` draws OS entropy).
    pub seed: Option<u64>,
}

impl Default for CsbmConfig<'_> {
    fn default() -> Self {
        Self {
            n_nodes: 100,
            n_communities: 2,
            homophily: 0.7,
            avg_degree: 5.0,
            feat_dim: 16,
            mu: 1.0,
            feature_dist: "gaussian",
            class_weights: None,
            theta_exponent: None,
            p_triangle: 0.0,
            feat_noise_ratio: 0.0,
            ensure_connected: false,
            p_in_override: None,
            p_out_override: None,
            b_matrix: None,
            centroids_override: None,
            covariance: None,
            seed: None,
        }
    }
}

/// Node feature noise distribution for cSBM generation.
enum FeatDist {
    /// Zero-mean unit-variance Gaussian.
    Gaussian,
    /// Uniform on `[-√3, √3]` (unit variance).
    Uniform,
    /// Laplacian with unit variance (scale = 1/√2).
    Laplacian,
}

// cSBM core

/// Cholesky decomposition of a positive-definite matrix (flat row-major, `dim`×`dim`).
///
/// Returns the lower-triangular factor `L` with `Σ = L · Lᵀ`, also flat
/// row-major (upper triangle stays zero). Used to generate correlated feature
/// vectors `ε = L · z` where `z ~ N(0, I)` — this lets cSBM users pass an
/// arbitrary covariance instead of being forced into iid noise.
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] if the matrix is not positive
/// definite (a non-positive pivot appears during reduction).
#[allow(
    clippy::suboptimal_flops,
    reason = "preserves exact IEEE rounding during Cholesky factorisation"
)]
fn cholesky_decompose(matrix: &[f64], dim: usize) -> Result<Vec<f64>, SynthGraphError> {
    let mut lower = vec![0.0f64; dim * dim];
    for col_idx in 0..dim {
        let mut pivot_accum = matrix[col_idx * dim + col_idx];
        for reduction_idx in 0..col_idx {
            pivot_accum -=
                lower[col_idx * dim + reduction_idx] * lower[col_idx * dim + reduction_idx];
        }
        if !(pivot_accum > 0.0 && pivot_accum.is_finite()) {
            return Err(SynthGraphError::InvalidParameter(format!(
                "covariance matrix is not positive definite \
                 (pivot [{col_idx},{col_idx}] = {pivot_accum:.6e} after reduction)",
            )));
        }
        lower[col_idx * dim + col_idx] = pivot_accum.sqrt();
        for row_idx in (col_idx + 1)..dim {
            let mut entry_accum = matrix[row_idx * dim + col_idx];
            for reduction_idx in 0..col_idx {
                entry_accum -=
                    lower[row_idx * dim + reduction_idx] * lower[col_idx * dim + reduction_idx];
            }
            let entry = entry_accum / lower[col_idx * dim + col_idx];
            if !entry.is_finite() {
                return Err(SynthGraphError::InvalidParameter(format!(
                    "covariance matrix Cholesky entry [{row_idx},{col_idx}] overflowed"
                )));
            }
            lower[row_idx * dim + col_idx] = entry;
        }
    }
    Ok(lower)
}

/// Applies lower-triangular Cholesky factor `L` to `standard_normal_sample`,
/// writing `L · standard_normal_sample` into `output`. When the factor is
/// absent (identity covariance) the input is copied through unchanged — this
/// is the iid-noise fast path.
#[inline]
fn apply_chol_or_copy(
    cholesky_factor: Option<&[f64]>,
    standard_normal_sample: &[f64],
    output: &mut [f64],
    dim: usize,
) {
    match cholesky_factor {
        Some(lower) => {
            for row_idx in 0..dim {
                output[row_idx] = (0..=row_idx)
                    .map(|reduction_idx| {
                        lower[row_idx * dim + reduction_idx] * standard_normal_sample[reduction_idx]
                    })
                    .sum();
            }
        }
        None => output.copy_from_slice(standard_normal_sample),
    }
}

/// Pushes one node's worth of features into `x_flat` given the per-feature
/// correlated noise already in `correlated_noise_buffer`.
fn push_node_features(
    x_flat: &mut Vec<f32>,
    centroids: &[f64],
    correlated_noise_buffer: &[f64],
    feat_dim: usize,
    class_idx: usize,
    mu: f64,
) -> Result<(), SynthGraphError> {
    let centroid_offset = class_idx * feat_dim;
    for (feat_idx, &noise_value) in correlated_noise_buffer.iter().enumerate() {
        // Two rounded ops (not `mul_add`) to keep the blessed IEEE result.
        let scaled = mu * centroids[centroid_offset + feat_idx];
        #[allow(
            clippy::cast_possible_truncation,
            reason = "f32 features are checked finite right after the cast"
        )]
        let value = (scaled + noise_value) as f32;
        if !value.is_finite() {
            return Err(SynthGraphError::Feature(format!(
                "generated feature at dim {feat_idx} overflowed f32 (mu={mu})"
            )));
        }
        x_flat.push(value);
    }
    Ok(())
}

/// Generates the per-node correlated feature block (`x_flat`) for the cSBM.
///
/// # Errors
/// Propagates a Cholesky failure or an (unreachable) invalid noise scale.
/// Reassigns a node to a wrong class with probability `feat_noise_ratio`
/// (per-node label noise); returns the true class otherwise.
fn perturbed_class(
    true_class: usize,
    n_communities: usize,
    feat_noise_ratio: f64,
    rng: &mut ChaCha8Rng,
) -> usize {
    if n_communities > 1 && feat_noise_ratio > 0.0 && rng.gen::<f64>() < feat_noise_ratio {
        let class_shift = rng.gen_range(1..n_communities);
        (true_class + class_shift) % n_communities
    } else {
        true_class
    }
}

/// Runs the shared per-node feature loop: draw each raw noise value from
/// `sample_noise`, correlate it through the Cholesky factor, and append the row.
fn fill_feature_rows(
    config: &CsbmConfig<'_>,
    labels: &[usize],
    centroids: &[f64],
    chol: Option<&[f64]>,
    rng: &mut ChaCha8Rng,
    x_flat: &mut Vec<f32>,
    mut sample_noise: impl FnMut(&mut ChaCha8Rng) -> f64,
) -> Result<(), SynthGraphError> {
    let mut standard_normal_buffer = vec![0.0f64; config.feat_dim];
    let mut correlated_noise_buffer = vec![0.0f64; config.feat_dim];
    for &label in labels {
        let class_idx = perturbed_class(label, config.n_communities, config.feat_noise_ratio, rng);
        for sample_slot in &mut standard_normal_buffer {
            *sample_slot = sample_noise(rng);
        }
        apply_chol_or_copy(
            chol,
            &standard_normal_buffer,
            &mut correlated_noise_buffer,
            config.feat_dim,
        );
        push_node_features(
            x_flat,
            centroids,
            &correlated_noise_buffer,
            config.feat_dim,
            class_idx,
            config.mu,
        )?;
    }
    Ok(())
}

fn generate_node_features(
    config: &CsbmConfig<'_>,
    dist_enum: &FeatDist,
    labels: &[usize],
    rng: &mut ChaCha8Rng,
) -> Result<Vec<f32>, SynthGraphError> {
    let feat_dim = config.feat_dim;
    // Checked first: the centroids are no longer than the features (n_communities <= n_nodes).
    let x_len = config.n_nodes.checked_mul(feat_dim).ok_or_else(|| {
        SynthGraphError::Feature(format!(
            "n_nodes ({}) * feat_dim ({feat_dim}) overflows usize",
            config.n_nodes
        ))
    })?;
    if x_len > crate::sampling::MAX_FEATURE_FLOATS {
        return Err(SynthGraphError::InvalidParameter(format!(
            "feature buffer size n_nodes ({}) * feat_dim ({feat_dim}) = {x_len} exceeds MAX_FEATURE_FLOATS ({})",
            config.n_nodes,
            crate::sampling::MAX_FEATURE_FLOATS
        )));
    }

    // Use caller-supplied centroids or generate `N(0, 1/√feat_dim)` defaults.
    let owned_centroids: Vec<f64>;
    let centroids: &[f64] = if let Some(supplied) = config.centroids_override {
        supplied
    } else {
        let centroid_count = config.n_communities.checked_mul(feat_dim).ok_or_else(|| {
            SynthGraphError::Feature(format!(
                "n_communities ({}) * feat_dim ({feat_dim}) overflows usize",
                config.n_communities
            ))
        })?;
        let centroid_std = (1.0_f64 / plekton_metrics::count_to_f64(feat_dim)).sqrt();
        let Ok(centroid_dist) = Normal::new(0.0_f64, centroid_std) else {
            return Err(SynthGraphError::InvalidParameter(
                "centroid scale must be positive".into(),
            ));
        };
        let mut buf = Vec::new();
        buf.try_reserve(centroid_count).map_err(|_| {
            SynthGraphError::GenerationFailed(format!(
                "cannot allocate {centroid_count} centroid values"
            ))
        })?;
        buf.extend((0..centroid_count).map(|_| centroid_dist.sample(rng)));
        owned_centroids = buf;
        &owned_centroids
    };

    // Pre-compute Cholesky factor L once (None → Z_i ~ N(0,I) / U / Laplacian iid).
    let chol: Option<Vec<f64>> = match config.covariance {
        Some(cov) => Some(cholesky_decompose(cov, feat_dim)?),
        None => None,
    };

    let mut x_flat: Vec<f32> = Vec::new();
    x_flat.try_reserve(x_len).map_err(|_| {
        SynthGraphError::GenerationFailed(format!("cannot allocate {x_len} feature floats"))
    })?;
    let ch = chol.as_deref();
    match *dist_enum {
        FeatDist::Gaussian => {
            let Ok(gaussian_noise) = Normal::new(0.0_f64, 1.0_f64) else {
                return Err(SynthGraphError::InvalidParameter(
                    "gaussian noise scale must be positive".into(),
                ));
            };
            fill_feature_rows(config, labels, centroids, ch, rng, &mut x_flat, |r| {
                gaussian_noise.sample(r)
            })?;
        }
        FeatDist::Uniform => {
            let sqrt_three = 3.0_f64.sqrt();
            let uniform_noise = Uniform::new(-sqrt_three, sqrt_three);
            fill_feature_rows(config, labels, centroids, ch, rng, &mut x_flat, |r| {
                uniform_noise.sample(r)
            })?;
        }
        FeatDist::Laplacian => {
            let laplacian_scale = 1.0_f64 / 2.0_f64.sqrt();
            let Ok(exponential) = Exp::new(1.0_f64) else {
                return Err(SynthGraphError::InvalidParameter(
                    "exponential rate must be positive".into(),
                ));
            };
            let sign_uniform = Uniform::new(0.0_f64, 1.0_f64);
            fill_feature_rows(config, labels, centroids, ch, rng, &mut x_flat, |r| {
                let exponential_magnitude = exponential.sample(r);
                let sign_value = if sign_uniform.sample(r) < 0.5 {
                    1.0_f64
                } else {
                    -1.0_f64
                };
                laplacian_scale * exponential_magnitude * sign_value
            })?;
        }
    }
    Ok(x_flat)
}

/// Validates the cSBM scalar/array parameters and resolves the feature
/// distribution.
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] for any out-of-range,
/// mismatched, or non-finite input.
fn validate_csbm_params(config: &CsbmConfig<'_>) -> Result<FeatDist, SynthGraphError> {
    if config.n_nodes == 0 || config.n_communities == 0 {
        return Err(SynthGraphError::InvalidParameter(
            "n_nodes and n_communities must be > 0".into(),
        ));
    }
    if config.n_communities > config.n_nodes {
        return Err(SynthGraphError::InvalidParameter(
            "n_communities must be ≤ n_nodes".into(),
        ));
    }
    let has_explicit_probs = config.b_matrix.is_some()
        || (config.p_in_override.is_some() && config.p_out_override.is_some());
    if !has_explicit_probs {
        if !(0.0..=1.0).contains(&config.homophily) {
            return Err(SynthGraphError::InvalidParameter(
                "homophily must be in [0, 1]".into(),
            ));
        }
        if !config.avg_degree.is_finite() || config.avg_degree < 0.0 {
            return Err(SynthGraphError::InvalidParameter(
                "avg_degree must be finite and ≥ 0".into(),
            ));
        }
    }
    if config.feat_dim == 0 {
        return Err(SynthGraphError::InvalidParameter(
            "feat_dim must be > 0".into(),
        ));
    }
    if !config.mu.is_finite() || config.mu < 0.0 {
        return Err(SynthGraphError::InvalidParameter(
            "mu must be finite and ≥ 0".into(),
        ));
    }
    let dist_enum = match config.feature_dist {
        "gaussian" => FeatDist::Gaussian,
        "uniform" => FeatDist::Uniform,
        "laplacian" => FeatDist::Laplacian,
        other => {
            return Err(SynthGraphError::InvalidParameter(format!(
                "feature_dist must be 'gaussian', 'uniform', or 'laplacian'; got '{other}'"
            )));
        }
    };
    if let Some(gamma) = config.theta_exponent {
        if !gamma.is_finite() {
            return Err(SynthGraphError::InvalidParameter(
                "theta_exponent must be finite".into(),
            ));
        }
        if gamma <= 2.0 {
            return Err(SynthGraphError::InvalidParameter(
                "theta_exponent (γ) must be > 2 (finite-mean Pareto requirement)".into(),
            ));
        }
    }
    if !(0.0..=1.0).contains(&config.p_triangle) {
        return Err(SynthGraphError::InvalidParameter(
            "p_triangle must be in [0, 1]".into(),
        ));
    }
    if !(0.0..=1.0).contains(&config.feat_noise_ratio) {
        return Err(SynthGraphError::InvalidParameter(
            "feat_noise_ratio must be in [0, 1]".into(),
        ));
    }

    match (config.p_in_override, config.p_out_override) {
        (Some(p_in), Some(p_out)) => {
            if config.b_matrix.is_some() {
                return Err(SynthGraphError::InvalidParameter(
                    "b_matrix cannot be combined with p_in_override/p_out_override".into(),
                ));
            }
            if !(0.0..=1.0).contains(&p_in) || !(0.0..=1.0).contains(&p_out) {
                return Err(SynthGraphError::InvalidParameter(
                    "p_in_override and p_out_override must be in [0, 1]".into(),
                ));
            }
        }
        (None, None) => {}
        _ => {
            return Err(SynthGraphError::InvalidParameter(
                "p_in_override and p_out_override must both be set or both be None".into(),
            ));
        }
    }

    validate_csbm_arrays(config)?;
    Ok(dist_enum)
}

/// Validates the optional matrix inputs against the community/feature dims.
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] on a shape, symmetry, range,
/// or finiteness violation.
fn validate_csbm_arrays(config: &CsbmConfig<'_>) -> Result<(), SynthGraphError> {
    let n_communities = config.n_communities;
    let feat_dim = config.feat_dim;
    if let Some(bm) = config.b_matrix {
        crate::sbm::validate_b_matrix(bm, n_communities)?;
    }

    if let Some(centroids) = config.centroids_override {
        let expected = n_communities.checked_mul(feat_dim).ok_or_else(|| {
            SynthGraphError::InvalidParameter(format!(
                "n_communities ({n_communities}) * feat_dim ({feat_dim}) overflows usize"
            ))
        })?;
        if centroids.len() != expected {
            return Err(SynthGraphError::InvalidParameter(format!(
                "centroids must have length n_communities * feat_dim = {expected}, got {}",
                centroids.len()
            )));
        }
        if centroids.iter().any(|&value| !value.is_finite()) {
            return Err(SynthGraphError::InvalidParameter(
                "centroids must all be finite".into(),
            ));
        }
    }
    if let Some(cov) = config.covariance {
        let expected = feat_dim.checked_mul(feat_dim).ok_or_else(|| {
            SynthGraphError::InvalidParameter(format!("feat_dim ({feat_dim})² overflows usize"))
        })?;
        if cov.len() != expected {
            return Err(SynthGraphError::InvalidParameter(format!(
                "covariance must have length feat_dim² = {expected}, got {}",
                cov.len()
            )));
        }
        if cov.iter().any(|&v| !v.is_finite()) {
            return Err(SynthGraphError::InvalidParameter(
                "covariance entries must all be finite".into(),
            ));
        }
        for row in 0..feat_dim {
            for col in (row + 1)..feat_dim {
                let upper = cov[row * feat_dim + col];
                let lower = cov[col * feat_dim + row];
                if (upper - lower).abs() > 1e-9 {
                    return Err(SynthGraphError::InvalidParameter(format!(
                        "covariance must be symmetric: cov[{row},{col}]={upper} != cov[{col},{row}]={lower}"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Computes the per-community block sizes (from `class_weights` or an even
/// split), preserving the largest-remainder rounding.
///
/// # Errors
/// Returns [`SynthGraphError::InvalidParameter`] on a bad `class_weights` vector.
fn compute_block_sizes(
    n_nodes: usize,
    n_communities: usize,
    class_weights: Option<&[f64]>,
) -> Result<Vec<usize>, SynthGraphError> {
    // block sizes
    let block_sizes: Vec<usize> = if let Some(weights) = class_weights {
        if weights.len() != n_communities {
            return Err(SynthGraphError::InvalidParameter(format!(
                "class_weights length ({}) must equal n_communities ({})",
                weights.len(),
                n_communities
            )));
        }
        if weights
            .iter()
            .any(|&weight| !weight.is_finite() || weight < 0.0)
        {
            return Err(SynthGraphError::InvalidParameter(
                "class_weights values must all be finite and ≥ 0".into(),
            ));
        }
        let total_weight: f64 = weights.iter().sum();
        if (total_weight - 1.0).abs() > 1e-6 {
            return Err(SynthGraphError::InvalidParameter(format!(
                "class_weights must sum to 1.0, got {total_weight:.6}"
            )));
        }
        let n_float = plekton_metrics::count_to_f64(n_nodes);
        let exact: Vec<f64> = weights
            .iter()
            .map(|&weight| (weight / total_weight) * n_float)
            .collect();
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "exact_size is in [0, n_nodes] since weights are positive and normalised"
        )]
        let mut sizes: Vec<usize> = exact
            .iter()
            .map(|&exact_size| exact_size.floor() as usize)
            .collect();
        let remainder: usize = n_nodes.saturating_sub(sizes.iter().sum::<usize>());
        let mut fracs: Vec<(usize, f64)> = exact
            .iter()
            .enumerate()
            .map(|(frac_idx, &exact_size)| (frac_idx, exact_size - exact_size.floor()))
            .collect();
        fracs.sort_unstable_by(|lhs, rhs| rhs.1.total_cmp(&lhs.1).then_with(|| lhs.0.cmp(&rhs.0)));
        for &(block_idx, _) in fracs.iter().take(remainder) {
            sizes[block_idx] += 1;
        }
        if sizes.contains(&0) {
            return Err(SynthGraphError::InvalidParameter(
                "some blocks have zero nodes; increase n_nodes or adjust class_weights".into(),
            ));
        }
        sizes
    } else {
        let base_size = n_nodes / n_communities;
        let remainder = n_nodes % n_communities;
        (0..n_communities)
            .map(|community_idx| base_size + usize::from(community_idx < remainder))
            .collect()
    };
    Ok(block_sizes)
}

/// Samples the cSBM edge list (block structure + optional triangle closure)
/// and returns it alongside the per-node community labels.
///
/// # Errors
/// Propagates a degree-correction (`compute_dc_theta`) failure.
/// Sampled cSBM graph: the canonical edge list plus per-node community labels.
type SampledGraph = (Vec<(i64, i64)>, Vec<usize>);

/// Closes triangles: for each existing edge (w.p. `p_triangle`) links a random
/// neighbour of one endpoint to the other, adding a third edge.
fn close_triangles(
    edges: &mut Vec<(i64, i64)>,
    adj: &mut [Vec<usize>],
    edge_set: &mut HashSet<(usize, usize)>,
    p_triangle: f64,
    rng: &mut ChaCha8Rng,
) {
    // Iterate pre-triangle edges by index bound (`0..initial_len`) so we never
    // clone `edges` or iterate a non-deterministic `HashSet`.
    let initial_len = edges.len();
    for edge_idx in 0..initial_len {
        let (src, dst) = edges[edge_idx];
        let (Ok(endpoint_a), Ok(endpoint_b)) = (usize::try_from(src), usize::try_from(dst)) else {
            continue;
        };
        if endpoint_a >= adj.len() || endpoint_b >= adj.len() {
            continue;
        }
        if rng.gen::<f64>() < p_triangle {
            let (hub, other) = if rng.gen::<bool>() {
                (endpoint_a, endpoint_b)
            } else {
                (endpoint_b, endpoint_a)
            };
            // `other` appears once in `adj[hub]`, so `adj[hub].len() - 1` is the exact
            // witness count without allocating a temporary Vec.
            let candidate_count = adj[hub].len().saturating_sub(1);
            if candidate_count == 0 {
                continue;
            }
            let pick = rng.gen_range(0..candidate_count);
            let Some(witness) = adj[hub].iter().copied().filter(|&w| w != other).nth(pick) else {
                continue;
            };
            let key = (other.min(witness), other.max(witness));
            if edge_set.insert(key) {
                edges.push((
                    i64::try_from(key.0).unwrap_or(i64::MAX),
                    i64::try_from(key.1).unwrap_or(i64::MAX),
                ));
                adj[other].push(witness);
                adj[witness].push(other);
            }
        }
    }
}

/// Stitches disconnected components into one graph by bridging each extra
/// component to a random node of the main component.
fn stitch_connectivity(
    edges: &mut Vec<(i64, i64)>,
    adj: &[Vec<usize>],
    n_nodes: usize,
    rng: &mut ChaCha8Rng,
) {
    let mut visited = vec![false; n_nodes];
    let mut main_component: Vec<usize> = Vec::new();
    visited[0] = true;
    main_component.push(0);
    let mut head = 0;
    while head < main_component.len() {
        let current = main_component[head];
        head += 1;
        for &neighbor in &adj[current] {
            if !visited[neighbor] {
                visited[neighbor] = true;
                main_component.push(neighbor);
            }
        }
    }
    let mut next_unvisited = 1usize;
    while next_unvisited < n_nodes {
        while next_unvisited < n_nodes && visited[next_unvisited] {
            next_unvisited += 1;
        }
        if next_unvisited >= n_nodes {
            break;
        }
        let unvisited_start = next_unvisited;
        next_unvisited += 1;
        let mut component: Vec<usize> = vec![unvisited_start];
        visited[unvisited_start] = true;
        let mut head2 = 0;
        while head2 < component.len() {
            let current = component[head2];
            head2 += 1;
            for &neighbor in &adj[current] {
                if !visited[neighbor] {
                    visited[neighbor] = true;
                    component.push(neighbor);
                }
            }
        }
        let bridge_src = component[0];
        let bridge_dst = main_component[rng.gen_range(0..main_component.len())];
        // `bridge_src` and `bridge_dst` are in distinct components, so the edge cannot already exist.
        let key = (bridge_src.min(bridge_dst), bridge_src.max(bridge_dst));
        edges.push((
            i64::try_from(key.0).unwrap_or(i64::MAX),
            i64::try_from(key.1).unwrap_or(i64::MAX),
        ));
        main_component.extend_from_slice(&component);
    }
}

fn project_csbm_edges(
    n_nodes: usize,
    block_sizes: &[usize],
    b_matrix: Option<&[f64]>,
    p_in: f64,
    p_out: f64,
) -> Result<usize, SynthGraphError> {
    let n_communities = block_sizes.len();
    let expected_edges_f = b_matrix.map_or_else(
        || {
            let n_f = plekton_metrics::count_to_f64(n_nodes);
            let mut intra = 0.0_f64;
            for &sz in block_sizes {
                let s = plekton_metrics::count_to_f64(sz);
                intra = (s * (s - 1.0)).mul_add(0.5, intra);
            }
            let total_pairs = n_f * (n_f - 1.0) * 0.5;
            let inter = (total_pairs - intra).max(0.0);
            intra.mul_add(p_in, inter * p_out)
        },
        |bm| {
            let mut acc = 0.0_f64;
            for a in 0..n_communities {
                let sa = plekton_metrics::count_to_f64(block_sizes[a]);
                acc = (sa * (sa - 1.0) * 0.5).mul_add(bm[a * n_communities + a], acc);
                for b in (a + 1)..n_communities {
                    let sb = plekton_metrics::count_to_f64(block_sizes[b]);
                    acc = (sa * sb).mul_add(bm[a * n_communities + b], acc);
                }
            }
            acc
        },
    );
    if !expected_edges_f.is_finite()
        || expected_edges_f > plekton_metrics::count_to_f64(crate::sampling::MAX_GENERATED_EDGES)
    {
        return Err(SynthGraphError::InvalidParameter(format!(
            "projected cSBM edge count (~{expected_edges_f:.0}) exceeds MAX_GENERATED_EDGES ({})",
            crate::sampling::MAX_GENERATED_EDGES
        )));
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "expected_edges_f is finite, non-negative, and <= MAX_GENERATED_EDGES"
    )]
    Ok((expected_edges_f * 1.15) as usize)
}

fn sample_csbm_edges(
    config: &CsbmConfig<'_>,
    block_sizes: &[usize],
    rng: &mut ChaCha8Rng,
) -> Result<SampledGraph, SynthGraphError> {
    let n_nodes = config.n_nodes;
    let n_communities = config.n_communities;
    let mut labels = vec![0usize; n_nodes];
    {
        let mut offset = 0usize;
        for (community_idx, &community_size) in block_sizes.iter().enumerate() {
            for label in &mut labels[offset..offset + community_size] {
                *label = community_idx;
            }
            offset += community_size;
        }
    }

    let mut block_nodes: Vec<Vec<usize>> = vec![Vec::new(); n_communities];
    for (node_idx, &community) in labels.iter().enumerate() {
        block_nodes[community].push(node_idx);
    }

    let (p_in, p_out) = match (config.p_in_override, config.p_out_override) {
        (Some(p_in), Some(p_out)) => (p_in, p_out),
        // The matrix holds every probability; the two scalars are not read.
        _ if config.b_matrix.is_some() => (0.0, 0.0),
        _ => block_edge_probs(block_sizes, n_nodes, config.homophily, config.avg_degree)?,
    };

    let correction = config
        .theta_exponent
        .map_or(DegreeCorrection::Off, |exponent| DegreeCorrection::Drawn {
            exponent,
        });
    let use_dc = correction.is_corrected();
    let (theta, block_max_theta) =
        compute_dc_theta(correction, n_nodes, &labels, &block_nodes, rng)?;

    let need_adj = config.p_triangle > 0.0 || config.ensure_connected;
    let reserve_edges = project_csbm_edges(n_nodes, block_sizes, config.b_matrix, p_in, p_out)?;
    let mut edges: Vec<(i64, i64)> = Vec::new();
    edges.try_reserve(reserve_edges).map_err(|_| {
        SynthGraphError::GenerationFailed(format!(
            "cannot allocate buffer for ~{reserve_edges} expected cSBM edges"
        ))
    })?;
    let intra_only = config.b_matrix.is_none() && p_out == 0.0;
    crate::sampling::sample_all_blocks_inner(
        &block_nodes,
        &theta,
        &block_max_theta,
        use_dc,
        intra_only,
        |block_a, block_b| {
            config
                .b_matrix
                .map_or(if block_a == block_b { p_in } else { p_out }, |bm| {
                    bm[block_a * n_communities + block_b]
                })
        },
        rng,
        &mut edges,
    );

    // adjacency list (needed for triangle closing / connectivity stitching);
    // `edge_set` is only needed when `p_triangle > 0.0` checks candidate edges.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); if need_adj { n_nodes } else { 0 }];
    let mut edge_set: HashSet<(usize, usize)> = if config.p_triangle > 0.0 {
        HashSet::with_capacity(edges.len())
    } else {
        HashSet::new()
    };
    if need_adj {
        for &(src, dst) in &edges {
            let (Ok(src_idx), Ok(dst_idx)) = (usize::try_from(src), usize::try_from(dst)) else {
                continue;
            };
            if src_idx >= n_nodes || dst_idx >= n_nodes {
                continue;
            }
            if config.p_triangle > 0.0 {
                let key = (src_idx.min(dst_idx), src_idx.max(dst_idx));
                if edge_set.insert(key) {
                    adj[src_idx].push(dst_idx);
                    adj[dst_idx].push(src_idx);
                }
            } else {
                adj[src_idx].push(dst_idx);
                adj[dst_idx].push(src_idx);
            }
        }
    }

    // triangle closing (randomly pick which endpoint is the hub)
    if config.p_triangle > 0.0 {
        close_triangles(&mut edges, &mut adj, &mut edge_set, config.p_triangle, rng);
    }

    // connectivity stitching
    if config.ensure_connected && n_nodes > 0 {
        stitch_connectivity(&mut edges, &adj, n_nodes, rng);
    }
    Ok((edges, labels))
}

/// Generates a cSBM graph with node features; returns a pure-Rust result with no Python types.
///
/// # Errors
/// Returns [`SynthGraphError`] if the parameters are invalid (e.g. mismatched
/// dimensions) or the supplied covariance is not positive-definite (Cholesky fails).
pub fn generate_csbm(config: &CsbmConfig<'_>) -> Result<CsbmCoreResult, SynthGraphError> {
    check_size("n_nodes", config.n_nodes)?;
    let dist_enum = validate_csbm_params(config)?;
    let block_sizes =
        compute_block_sizes(config.n_nodes, config.n_communities, config.class_weights)?;
    let mut rng = seeded_rng(config.seed);
    let (edges, labels) = sample_csbm_edges(config, &block_sizes, &mut rng)?;
    let effective_h = edge_homophily(&edges, &labels)?;
    let x_flat = generate_node_features(config, &dist_enum, &labels, &mut rng)?;

    Ok(CsbmCoreResult {
        canonical_edges: edges,
        labels,
        x_flat,
        effective_h,
        n_nodes: config.n_nodes,
        feat_dim: config.feat_dim,
    })
}
