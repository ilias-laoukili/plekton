# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Type stubs for the compiled Rust extension ``plekton._plekton``.

Low-level surface: every argument is explicit (seeds included) and edges are
``int64[E, 2]`` arrays. The public API in ``plekton`` wraps these into
:class:`plekton.Graph`.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Largest number of snapshots in a snapshot sequence.
MAX_SNAPSHOTS: int

# ─── Synthetic graph generators ──────────────────────────────────────────────

def generate_sbm(
    n_nodes: int,
    n_communities: int,
    p_in: float,
    p_out: float,
    theta_exponent: float | None,
    seed: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], float | None]:
    """Generate an SBM or exact O(N + E) DC-SBM graph.

    Returns ``(edges [E, 2], labels [N], effective_h)``; ``effective_h`` is ``None`` without edges.
    """

def generate_sbm_from_fit(
    n_nodes: int,
    block_sizes: Sequence[int],
    b_matrix: NDArray[np.float64],
    theta: NDArray[np.float64] | None,
    seed: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], float | None]:
    """Generate a graph from an arbitrary fitted blockmodel ``(block_sizes, b_matrix, theta)``.

    Returns ``(edges [E, 2], labels [N], effective_h)``; ``effective_h`` is ``None`` without edges.
    """

def generate_ba(
    n_nodes: int,
    m: int,
    m0: int | None,
    n_communities: int,
    seed: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64], float | None]:
    """Generate a Barabási–Albert preferential-attachment graph.

    Returns ``(edges [E, 2], labels [N], effective_h)``; ``effective_h`` is ``None`` without edges.
    """

def generate_csbm(
    n_nodes: int,
    n_communities: int,
    homophily: float,
    avg_degree: float,
    feat_dim: int,
    mu: float,
    feature_dist: str,
    class_weights: Sequence[float] | None,
    theta_exponent: float | None,
    p_triangle: float,
    feat_noise_ratio: float,
    ensure_connected: bool,
    p_in_override: float | None,
    p_out_override: float | None,
    b_matrix: Sequence[float] | None,
    centroids: Sequence[float] | None,
    covariance: Sequence[float] | None,
    seed: int,
) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.int64], float | None]:
    """Generate a contextual SBM graph with correlated node features.

    Returns ``(edges [E, 2], x [N, F], labels [N], effective_h)``; ``effective_h`` is ``None`` without edges.
    """

def generate_bter(
    degree_counts: Sequence[tuple[int, int]],
    clustering_by_degree: Sequence[tuple[int, float]],
    seed: int,
) -> tuple[NDArray[np.int64], int]:
    """Generate a BTER graph returning ``(edges [E, 2], n_nodes)``."""

def generate_hyperbolic(
    n_nodes: int,
    avg_degree: float,
    gamma: float,
    temperature: float,
    include_coords: bool,
    seed: int,
) -> tuple[NDArray[np.int64], NDArray[np.float32] | None, float]:
    """Generate a hyperbolic ``S^1 / H^2`` graph returning ``(edges, optional coords, mu)``."""

def generate_agm(
    n_nodes: int,
    community_members: Sequence[Sequence[tuple[int, float]]],
    background_prob: float,
    seed: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64] | None, list[list[int]]]:
    """Generate an AGM / BIGCLAM graph returning ``(edges, optional labels, memberships)``."""

def generate_overlapping_sbm(
    n_nodes: int,
    n_communities: int,
    avg_memberships: float,
    affiliation_strength: float,
    background_prob: float,
    seed: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64] | None, list[list[int]]]:
    """Generate an overlapping SBM via AGM returning ``(edges, optional labels, memberships)``."""

# ─── JSON serialization & config dispatch ────────────────────────────────────

def graph_to_json(
    edge_index: NDArray[np.int64],
    n_nodes: int,
    labels: NDArray[np.int64] | None = None,
    x: NDArray[np.float64] | None = None,
    path: str | None = None,
    weights: NDArray[np.float64] | None = None,
    directed: bool = False,
    seed: int | None = None,
    metadata_json: str | None = None,
) -> str:
    """Serialise a graph into canonical ``plekton.graph/v2`` JSON."""

def json_to_graph(
    json_str: str,
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    bool,
    str,
]:
    """Parse ``plekton.graph/v1`` or ``v2`` JSON into ``(edges, labels?, x?, weights?, directed, metadata)``."""

def generate_from_config(config_json: str) -> str:
    """Generate a graph from a JSON configuration contract and return canonical JSON."""

# ─── Multi-attribute mixing graphs ───────────────────────────────────────────

def mixing_graph_native(
    nodes: int,
    attributes: dict[str, list[str]] | None,
    groups: list[str | None] | None,
    degrees: list[int] | None,
    mean_degree: float | None,
    degree_spread: float,
    max_degree: int | None,
    mixing: dict[str, dict[str, Any]] | None,
    clustering: float | None,
    strength: dict[str, Any] | None,
    directed: bool,
    popularity_spread: float,
    seed: int,
) -> dict[str, Any]:
    """Generate a multi-attribute mixing graph with zero-copy NumPy arrays."""

def generate_mixing_graph_json_py(request_json: str) -> str:
    """JSON-in / JSON-out entry point for ``mixing_graph``."""

# ─── Submodules ──────────────────────────────────────────────────────────────

class fit:  # noqa: N801 - mirrors PyO3 submodule name
    """DC-SBM blockmodel estimation and community detection bindings."""

    @staticmethod
    def fit_blockmodel(
        edges: NDArray[np.int64],
        n_nodes: int,
        labels: NDArray[np.int64] | None,
        attribute: str,
        seed: int,
        max_rounds: int,
    ) -> dict[str, Any]:
        """Estimate DC-SBM block sizes, K×K mixing matrix, and per-node degree weights θ."""

    @staticmethod
    def fit_bter(
        edges: NDArray[np.int64],
        n_nodes: int,
    ) -> dict[str, Any]:
        """Estimate BTER ``degree_counts`` and ``clustering_by_degree``."""

    @staticmethod
    def label_propagation(
        edges: NDArray[np.int64],
        n_nodes: int,
        seed: int,
        max_rounds: int,
    ) -> tuple[NDArray[np.int64], bool]:
        """Run asynchronous seeded label propagation; returns ``(labels [N], converged)``."""

    @staticmethod
    def overlapping_communities(
        edges: NDArray[np.int64],
        n_nodes: int,
        seed: int,
        rounds: int,
        threshold: float,
    ) -> list[list[int]]:
        """Detect overlapping communities via SLPA."""

class metrics:  # noqa: N801 - mirrors PyO3 submodule name
    """Structural graph metrics over ``[E, 2]`` canonical edge lists."""

    @staticmethod
    def homophily(edges: NDArray[np.int64], labels: NDArray[np.int64]) -> float | None:
        """Edge homophily (fraction of intra-community edges), or ``None`` if undefined."""

    @staticmethod
    def node_homophily(
        n_nodes: int,
        edges: NDArray[np.int64],
        labels: NDArray[np.int64],
    ) -> float | None:
        """Mean per-node fraction of same-label neighbours (excluding isolates), or ``None``."""

    @staticmethod
    def adjusted_homophily(
        edges: NDArray[np.int64],
        labels: NDArray[np.int64],
    ) -> float | None:
        """Degree-adjusted homophily (Platonov et al., NeurIPS 2023), or ``None``."""

    @staticmethod
    def label_informativeness(
        edges: NDArray[np.int64],
        labels: NDArray[np.int64],
    ) -> float | None:
        """Label informativeness ``I(y_u; y_v) / H(y)`` (Platonov et al., NeurIPS 2023), or ``None``."""

    @staticmethod
    def dirichlet_energy(
        n_nodes: int,
        edges: NDArray[np.int64],
        weights: NDArray[np.float64] | None,
        features: NDArray[np.float64],
        normalized: bool,
    ) -> float | None:
        """Unnormalized or degree-normalized Dirichlet energy of node features, or ``None``."""

    @staticmethod
    def clustering(n_nodes: int, edges: NDArray[np.int64]) -> float | None:
        """Mean local clustering coefficient, or ``None`` above threshold / undefined."""

    @staticmethod
    def transitivity(n_nodes: int, edges: NDArray[np.int64]) -> float | None:
        """Global transitivity (3 * triangles / open_triplets), or ``None`` if undefined."""

    @staticmethod
    def assortativity(n_nodes: int, edges: NDArray[np.int64]) -> float | None:
        """Newman's degree assortativity r, or ``None`` if edgeless or regular."""

    @staticmethod
    def components(n_nodes: int, edges: NDArray[np.int64]) -> int:
        """Count connected components."""

    @staticmethod
    def density(n_nodes: int, n_edges: int) -> float | None:
        """Undirected graph density ``2E / (N * (N - 1))``, or ``None`` below two nodes."""

    @staticmethod
    def attribute_mixing(
        edges: NDArray[np.int64],
        labels: NDArray[np.int64],
    ) -> dict[str, Any] | None:
        """Attribute mixing report ``{"within", "random", "r"}``, or ``None`` if edgeless."""

    @staticmethod
    def degree_summary(n_nodes: int, edges: NDArray[np.int64]) -> dict[str, Any] | None:
        """Degree summary ``{"mean", "max", "p50", "p90", "p99", "gini"}``."""

    @staticmethod
    def degree_ks(
        n_nodes_a: int,
        edges_a: NDArray[np.int64],
        n_nodes_b: int,
        edges_b: NDArray[np.int64],
    ) -> float | None:
        """Two-sample KS distance in ``[0, 1]`` between two graphs' degree distributions."""

class sparsify:  # noqa: N801 - mirrors PyO3 submodule name
    """Edge scoring, approximate effective resistance, and sparsification bindings."""

    @staticmethod
    def similarity_scores(
        edges: NDArray[np.int64],
        n_nodes: int,
        metric: str,
        features: NDArray[np.float32] | None,
    ) -> NDArray[np.float64]:
        """Compute per-edge similarity scores (``jaccard``, ``adamic_adar``, ``degree_product``, ``feature_cosine``)."""

    @staticmethod
    def approx_effective_resistance(
        edges: NDArray[np.int64],
        n_nodes: int,
        epsilon: float,
        seed: int,
        max_dim: int | None,
    ) -> NDArray[np.float64]:
        """Compute per-edge Spielman–Srivastava approximate effective resistance."""

    @staticmethod
    def approx_effective_resistance_weighted(
        edges: NDArray[np.int64],
        n_nodes: int,
        weights: NDArray[np.float64] | None,
        epsilon: float,
        seed: int,
        max_dim: int | None,
        max_cg_iters: int,
        cg_tol: float,
    ) -> tuple[NDArray[np.float64], float | None, bool, int, int, int]:
        """Compute weighted approximate effective resistance, total ER, and PCG diagnostics."""

    @staticmethod
    def select_mask(
        edges: NDArray[np.int64],
        n_nodes: int,
        scores: NDArray[np.float64],
        strategy: str,
        retention_ratio: float,
        keep_lowest: bool,
        min_per_node: int,
        seed: int,
        guard: str,
    ) -> NDArray[np.bool_]:
        """Select edges under ``threshold``, ``degree_aware``, or ``sampled``; guard ``none``, ``isolates``, or ``forest``."""

    @staticmethod
    def metric_backbone_mask(
        edges: NDArray[np.int64],
        n_nodes: int,
        distances: NDArray[np.float64],
        epsilon: float,
        distances_are_similarity: bool,
        similarity_transform: str = "linear",
    ) -> NDArray[np.bool_]:
        """Keep shortest-path-preserving metric-backbone edges."""

    @staticmethod
    def spectral_sparsify(
        edges: NDArray[np.int64],
        n_nodes: int,
        weights: NDArray[np.float64] | None,
        retention_ratio: float,
        mode: str,
        n_samples: int | None,
        epsilon: float,
        seed: int,
        max_dim: int | None,
        max_cg_iters: int,
        cg_tol: float,
    ) -> tuple[NDArray[np.bool_], NDArray[np.float64], bool, int, int, int]:
        """Spielman–Srivastava spectral sparsification with unbiased edge reweighting."""

    @staticmethod
    def disparity_filter(
        edges: NDArray[np.int64],
        n_nodes: int,
        weights: NDArray[np.float64],
        alpha: float,
        correction: str,
    ) -> tuple[NDArray[np.bool_], NDArray[np.float64], NDArray[np.float64]]:
        """Serrano–Boguñá–Vespignani disparity filter backbone extraction."""

class null:  # noqa: N801 - mirrors PyO3 submodule name
    """Degree-preserving null models and Rayon Monte Carlo significance tests."""

    @staticmethod
    def is_graphical(degrees: NDArray[np.int64]) -> bool:
        """Exact O(N log N) Erdős–Gallai graphicability test."""

    @staticmethod
    def configuration_model_simple(
        degrees: NDArray[np.int64],
        n_swaps: int | None,
        seed: int,
    ) -> NDArray[np.int64]:
        """Generate canonical simple undirected edges realising ``degrees`` exactly."""

    @staticmethod
    def rewire_degree_preserving(
        n_nodes: int,
        edges: NDArray[np.int64],
        n_swaps: int | None,
        seed: int,
    ) -> NDArray[np.int64]:
        """Maslov–Sneppen degree-preserving double-edge swap rewiring."""

    @staticmethod
    def rewire_degree_preserving_batch(
        n_nodes: int,
        edges: NDArray[np.int64],
        n_samples: int,
        n_swaps: int | None,
        seed: int,
    ) -> list[NDArray[np.int64]]:
        """Generate ``n_samples`` Rayon-parallelised deterministic degree-preserving rewirings."""

    @staticmethod
    def null_distribution(
        n_nodes: int,
        edges: NDArray[np.int64],
        labels: NDArray[np.int64] | None,
        metric: str,
        n_samples: int,
        n_swaps: int | None,
        seed: int,
    ) -> dict[str, Any]:
        """Rayon-parallelised Monte Carlo null distribution for a built-in metric."""

    @staticmethod
    def summarise_samples(
        observed: float | None,
        samples: list[float | None],
        seed: int,
    ) -> dict[str, Any]:
        """Summarise observed value against externally evaluated Monte Carlo null samples."""

class temporal:  # noqa: N801 - mirrors PyO3 submodule name
    """Deterministic temporal graph generators."""

    @staticmethod
    def generate_coupled_signals(
        n_nodes: int,
        edges: NDArray[np.int64],
        weights: NDArray[np.float64] | None,
        directed: bool,
        n_steps: int,
        n_dims: int,
        coupling: float,
        persistence: float,
        noise_std: float,
        seed: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Generate coupled autoregressive node signals ``(N, T, d)`` and ``times (T,)``."""

    @staticmethod
    def generate_temporal_events(
        n_nodes: int,
        n_communities: int,
        duration: float,
        rate: float,
        homophily: float,
        burstiness: float,
        activity_exponent: float | None,
        hawkes_decay: float | None,
        directed: bool,
        seed: int,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]:
        """Generate continuous-time ADN + Hawkes events ``(event_ids, edges, timestamps, node_labels)``."""

    @staticmethod
    def generate_temporal_snapshots(
        n_nodes: int,
        n_communities: int,
        n_steps: int,
        p_in: float,
        p_out: float,
        p_stay: float,
        label_switch_prob: float,
        seed: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
        """Generate dynamic SBM snapshots ``(times, edges, offsets, labels_per_step)``."""

    @staticmethod
    def fit_hawkes_params(
        n_nodes: int,
        sources: NDArray[np.int64],
        timestamps: NDArray[np.float64],
        duration: float,
    ) -> tuple[float, float | None]:
        """Estimate exponential Hawkes ``(burstiness, hawkes_decay)`` via exact Ogata MLE."""

    @staticmethod
    def fit_hawkes_params_undirected(
        n_nodes: int,
        sources: NDArray[np.int64],
        targets: NDArray[np.int64],
        timestamps: NDArray[np.float64],
        duration: float,
    ) -> tuple[float, float | None]:
        """Estimate Hawkes ``(burstiness, hawkes_decay)`` when events hide their initiator."""
