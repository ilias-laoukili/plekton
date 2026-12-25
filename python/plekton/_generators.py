# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Synthetic graph generators. Each one returns a :class:`plekton.Graph`.

The Rust engine hands over the canonical ``(E, 2)`` edges, the labels and, for
the cSBM, the features without copying. ``Graph.metadata`` records the measured
``homophily`` and the ``seed`` that produced the graph: when ``seed`` is
``None`` one is drawn, used and recorded, so every graph can be regenerated.
A graph drawn without any edge has no homophily: ``metadata["homophily"]`` is
then ``None``, and ``metadata["metrics_skipped"]`` says why, as in the JSON.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from plekton import _plekton as _ext
from plekton._graph import Graph, trusted_graph
from plekton._seed import resolve_seed
from plekton._validate import check_float as _check_float
from plekton._validate import check_int as _check_int

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy.typing as npt

__all__ = [
    "generate_agm",
    "generate_agm_from_communities",
    "generate_ba",
    "generate_bter",
    "generate_bter_from_fit",
    "generate_csbm",
    "generate_hyperbolic",
    "generate_overlapping_sbm",
    "generate_sbm",
    "generate_sbm_from_fit",
]

_NDIM_2 = 2

# The reason the Rust JSON writer records for a graph without edges, word for word.
HOMOPHILY_WITHOUT_EDGES = "undefined here: the graph has no edges"


def _metadata(homophily: float | None, seed: int) -> dict[str, object]:
    """``{"homophily", "seed"}``, plus ``metrics_skipped`` when the homophily is undefined."""
    metadata: dict[str, object] = {"homophily": homophily, "seed": seed}
    if homophily is None:
        metadata["metrics_skipped"] = [{"metric": "homophily", "reason": HOMOPHILY_WITHOUT_EDGES}]
    return metadata


def generate_sbm(
    n_nodes: int,
    n_communities: int,
    p_in: float,
    p_out: float,
    *,
    theta_exponent: float | None = None,
    seed: int | None = None,
) -> Graph:
    """Stochastic block model, or exact O(N + E) DC-SBM when ``theta_exponent`` is set.

    ``n_nodes`` nodes in ``n_communities`` balanced blocks, intra-block edge
    probability ``p_in`` and inter-block ``p_out``; ``theta_exponent`` (> 2)
    draws Pareto degree weights. Each pair then links with its block's probability
    times both weights, at most 1, so an exponent near 2 gives somewhat fewer edges.
    Returns an undirected ``Graph`` with ``labels`` and
    ``metadata = {"homophily", "seed"}``.
    """
    n = _check_int("n_nodes", n_nodes, minimum=0)
    k = _check_int("n_communities", n_communities, minimum=0)
    used = resolve_seed(seed)
    edges, labels, homophily = _ext.generate_sbm(
        n,
        k,
        p_in,
        p_out,
        theta_exponent,
        used,
    )
    return trusted_graph(
        edges,
        n,
        labels=labels,
        metadata=_metadata(homophily, used),
    )


def generate_sbm_from_fit(
    n_nodes: int,
    block_sizes: Sequence[int],
    b_matrix: npt.ArrayLike,
    *,
    theta: npt.ArrayLike | None = None,
    seed: int | None = None,
) -> Graph:
    """Regenerate a graph from a fitted blockmodel ``(block_sizes, b_matrix, theta)``.

    Takes the output of :func:`plekton.fit.fit_blockmodel`. Nodes are laid out block by
    block: the first ``block_sizes[0]`` nodes form block 0, and ``theta`` holds one weight
    per node in that order. A fitted ``b_matrix`` needs its ``theta``: without it, the graph
    can have too many edges when degrees are uneven. Returns an undirected ``Graph`` with ``labels``
    and ``metadata = {"homophily", "seed"}``.
    """
    n = _check_int("n_nodes", n_nodes, minimum=0)
    sizes = [_check_int("block_sizes", s, minimum=0) for s in block_sizes]
    used = resolve_seed(seed)
    b = np.ascontiguousarray(b_matrix, dtype=np.float64)
    if b.ndim != _NDIM_2:
        msg = f"b_matrix must be a 2D (K, K) matrix, got shape {b.shape}"
        raise ValueError(msg)
    weights = None if theta is None else np.ascontiguousarray(theta, dtype=np.float64)
    edges, labels, homophily = _ext.generate_sbm_from_fit(
        n,
        sizes,
        b,
        weights,
        used,
    )
    return trusted_graph(
        edges,
        n,
        labels=labels,
        metadata=_metadata(homophily, used),
    )


def generate_ba(
    n_nodes: int,
    *,
    m: int = 2,
    m0: int | None = None,
    n_communities: int = 1,
    seed: int | None = None,
) -> Graph:
    """Barabási–Albert preferential attachment: ``m`` edges per new node.

    Growth starts from a clique of ``m0`` nodes (default ``m``). Labels are
    sequential blocks of ``n_nodes / n_communities`` nodes. Returns an undirected
    ``Graph`` with ``labels`` and ``metadata = {"homophily", "seed"}``.
    """
    n = _check_int("n_nodes", n_nodes, minimum=0)
    m_val = _check_int("m", m, minimum=0)
    m0_val = None if m0 is None else _check_int("m0", m0, minimum=0)
    k = _check_int("n_communities", n_communities, minimum=0)
    used = resolve_seed(seed)
    edges, labels, homophily = _ext.generate_ba(n, m_val, m0_val, k, used)
    return trusted_graph(
        edges,
        n,
        labels=labels,
        metadata=_metadata(homophily, used),
    )


def generate_csbm(  # noqa: PLR0913 - the cSBM keyword surface, one argument per knob
    n_nodes: int,
    n_communities: int,
    homophily: float,
    avg_degree: float,
    feat_dim: int,
    mu: float,
    *,
    feature_dist: str = "gaussian",
    class_weights: Sequence[float] | None = None,
    theta_exponent: float | None = None,
    p_triangle: float = 0.0,
    feat_noise_ratio: float = 0.0,
    ensure_connected: bool = False,
    p_in_override: float | None = None,
    p_out_override: float | None = None,
    b_matrix: Sequence[float] | None = None,
    centroids: Sequence[float] | None = None,
    covariance: Sequence[float] | None = None,
    seed: int | None = None,
) -> Graph:
    """Contextual SBM: block structure plus correlated ``feat_dim``-dimensional features.

    ``homophily`` is the target share of edges inside communities and ``avg_degree`` the
    target mean degree. With one community every edge is inside it, and ``avg_degree`` still
    holds. An ``avg_degree`` that would need an edge probability above 1 raises
    :class:`ValueError`, which names the largest one possible.

    Two options move the mean degree away from ``avg_degree``. ``theta_exponent`` (> 2) draws
    heavy-tailed degree weights whose probabilities are clipped at 1: near 2 the mean degree
    falls below the target. For 10 at 2.2, it is about 8.1 with 1000 nodes and 8.5 with 20 000.
    ``p_triangle`` adds edges: each sampled edge closes a triangle with that probability, and the
    homophily moves towards ``1 / n_communities``. With 2000 nodes, 4 communities,
    ``homophily=0.8`` and ``avg_degree=10``, ``p_triangle=0.3`` gives a mean degree near 12.9 and
    a homophily near 0.76.

    Class centroids are scaled by ``mu``; ``feature_dist`` is ``"gaussian"``,
    ``"uniform"`` or ``"laplacian"``. Returns an undirected ``Graph`` with
    ``labels``, ``x`` (float32 ``(n_nodes, feat_dim)``) and
    ``metadata = {"homophily", "seed"}``.
    """
    n = _check_int("n_nodes", n_nodes, minimum=0)
    k = _check_int("n_communities", n_communities, minimum=0)
    f_dim = _check_int("feat_dim", feat_dim, minimum=0)
    used = resolve_seed(seed)
    edges, x, labels, effective_h = _ext.generate_csbm(
        n,
        k,
        homophily,
        avg_degree,
        f_dim,
        mu,
        feature_dist,
        None if class_weights is None else list(class_weights),
        theta_exponent,
        p_triangle,
        feat_noise_ratio,
        ensure_connected,
        p_in_override,
        p_out_override,
        None if b_matrix is None else list(b_matrix),
        None if centroids is None else list(centroids),
        None if covariance is None else list(covariance),
        used,
    )
    return trusted_graph(
        edges,
        n,
        labels=labels,
        x=x,
        metadata=_metadata(effective_h, used),
    )


def generate_bter(
    degree_counts: Mapping[int, int] | Sequence[tuple[int, int]],
    clustering_by_degree: Mapping[int, float] | Sequence[tuple[int, float]] = (),
    *,
    seed: int | None = None,
) -> Graph:
    """Block Two-Level Erdős–Rényi (BTER) graph matching degrees and clustering.

    Implements C. Seshadhri, T. G. Kolda & A. Pinar, *Phys. Rev. E* 85, 056109
    (2012), https://doi.org/10.1103/PhysRevE.85.056109. ``degree_counts`` maps
    (or lists) ``(degree, count)`` pairs summing to ``n_nodes``;
    ``clustering_by_degree`` specifies the target mean local clustering
    coefficient in ``[0, 1]`` for degrees ``>= 2`` (omitted degrees default to
    ``0.0``).

    Degrees are met on average, and degrees that no simple graph can have raise
    :class:`ValueError` (an odd sum is accepted). Clustering usually lands somewhat above its
    target, because the second phase closes extra triangles. When high clustering ties up the
    low-degree nodes, hubs run out of partners: they then end up below their target, and
    low-degree nodes above.
    """
    raw_deg = degree_counts.items() if isinstance(degree_counts, Mapping) else degree_counts
    deg_pairs = [
        (_check_int("degree", d, minimum=0), _check_int("count", c, minimum=0)) for d, c in raw_deg
    ]
    raw_cc = (
        clustering_by_degree.items()
        if isinstance(clustering_by_degree, Mapping)
        else clustering_by_degree
    )
    cc_pairs = [
        (_check_int("degree", d, minimum=0), _check_float("clustering", cc)) for d, cc in raw_cc
    ]
    used = resolve_seed(seed)
    edges, n_nodes = _ext.generate_bter(deg_pairs, cc_pairs, used)
    return trusted_graph(
        edges,
        n_nodes,
        metadata={"model": "bter", "seed": used},
    )


def generate_bter_from_fit(
    fitted: Mapping[str, Any],
    *,
    seed: int | None = None,
) -> Graph:
    """Regenerate a BTER graph from the dictionary returned by :func:`plekton.fit.fit_bter`."""
    if not isinstance(fitted, Mapping):
        msg = f"generate_bter_from_fit expects a mapping from fit_bter, got {type(fitted).__name__}"
        raise TypeError(msg)
    if "degree_counts" not in fitted or "clustering_by_degree" not in fitted:
        msg = "fitted BTER dict must contain 'degree_counts' and 'clustering_by_degree'"
        raise ValueError(msg)
    return generate_bter(
        fitted["degree_counts"],
        fitted["clustering_by_degree"],
        seed=seed,
    )


def generate_hyperbolic(
    n_nodes: int,
    avg_degree: float,
    *,
    gamma: float = 2.5,
    temperature: float = 0.3,
    include_coords: bool = False,
    seed: int | None = None,
) -> Graph:
    """Hyperbolic geometric graph (``S^1 / H^2`` model).

    Implements D. Krioukov, F. Papadopoulos, M. Kitsak, A. Vahdat & M. Boguñá,
    *Phys. Rev. E* 82, 036106 (2010), https://doi.org/10.1103/PhysRevE.82.036106.
    Produces power-law degrees (exponent ``gamma > 2``), small-world distances,
    and tunable clustering controlled by ``temperature > 0`` (lower values yield
    stronger geometric clustering). When ``include_coords=True``, ``graph.x``
    holds the ``(n_nodes, 2)`` float32 hyperbolic coordinates ``(radius, angle)``.

    ``mu`` is calibrated so the expected mean degree is ``avg_degree``: exactly
    up to 1024 nodes, from a sample of nodes up to 4096 (within about 1-2 %), and
    over every pair of hidden degrees above (within about 1 % at 20,000 nodes and
    less on larger graphs). The realised degree adds sampling noise. A temperature
    so high that no ``mu`` reaches ``avg_degree`` raises :class:`ValueError`.
    """
    n = _check_int("n_nodes", n_nodes, minimum=0)
    deg = _check_float("avg_degree", avg_degree)
    g_exp = _check_float("gamma", gamma)
    temp = _check_float("temperature", temperature)
    if not isinstance(include_coords, bool):
        msg = f"include_coords must be a bool, got {type(include_coords).__name__}"
        raise TypeError(msg)
    used = resolve_seed(seed)
    edges, coords, mu = _ext.generate_hyperbolic(n, deg, g_exp, temp, include_coords, used)
    return trusted_graph(
        edges,
        n,
        x=coords,
        metadata={
            "model": "hyperbolic",
            "avg_degree": deg,
            "gamma": g_exp,
            "temperature": temp,
            "mu": mu,
            "seed": used,
        },
    )


def generate_agm(
    affiliations: npt.ArrayLike,
    *,
    background_prob: float = 0.0,
    seed: int | None = None,
) -> Graph:
    """Affiliation Graph Model (AGM / BIGCLAM) from a non-negative ``(N, K)`` matrix.

    Implements J. Yang & J. Leskovec, *WSDM* 2013,
    https://doi.org/10.1145/2433396.2433471. Pairs ``(u, v)`` connect
    independently with probability ``1 - (1 - background_prob) * exp(-F_u · F_v)``.
    When every node has at least one positive affiliation, ``graph.labels`` holds
    each node's dominant community ``argmax_c F[u, c]``; otherwise ``labels=None``.
    """
    arr = np.asarray(affiliations)
    if arr.ndim != _NDIM_2:
        msg = f"affiliations must be a 2D (n_nodes, n_communities) matrix, got shape {arr.shape}"
        raise ValueError(msg)
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        msg = f"affiliations must be a real numeric matrix, got dtype {arr.dtype}"
        raise TypeError(msg)
    f_mat = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.isfinite(f_mat).all() or (f_mat.size > 0 and float(np.min(f_mat)) < 0.0):
        msg = "affiliations must contain only finite non-negative values"
        raise ValueError(msg)
    n_nodes, n_comms = f_mat.shape
    bg = _check_float("background_prob", background_prob)
    comm_members: list[list[tuple[int, float]]] = []
    for c in range(n_comms):
        nz = np.flatnonzero(f_mat[:, c] > 0.0)
        comm_members.append([(int(u), float(f_mat[u, c])) for u in nz])
    used = resolve_seed(seed)
    edges, labels = _ext.generate_agm(n_nodes, comm_members, bg, used)
    return trusted_graph(
        edges,
        n_nodes,
        labels=labels,
        metadata={
            "model": "agm",
            "n_communities": n_comms,
            "background_prob": bg,
            "seed": used,
        },
    )


def generate_agm_from_communities(
    communities: Sequence[Sequence[int]],
    *,
    n_nodes: int,
    affiliation_strength: float = 1.0,
    background_prob: float = 0.0,
    seed: int | None = None,
) -> Graph:
    """AGM / BIGCLAM graph from community node lists (e.g. ``fit.overlapping_communities``).

    ``communities[c]`` lists the node IDs in ``0..n_nodes`` belonging to
    community ``c`` (duplicates within a community are deduplicated). Each
    membership receives uniform weight ``affiliation_strength > 0``.
    """
    n = _check_int("n_nodes", n_nodes, minimum=0)
    strength = _check_float("affiliation_strength", affiliation_strength)
    if strength <= 0.0:
        msg = f"affiliation_strength must be > 0, got {strength}"
        raise ValueError(msg)
    bg = _check_float("background_prob", background_prob)
    ordered_comms: list[list[tuple[int, float]]] = []
    for members in communities:
        seen_in_comm: set[int] = set()
        clean: list[tuple[int, float]] = []
        for raw_u in members:
            uid = _check_int("node_id", raw_u, minimum=0)
            if uid in seen_in_comm:
                continue
            seen_in_comm.add(uid)
            clean.append((uid, strength))
        ordered_comms.append(clean)
    used = resolve_seed(seed)
    edges, labels = _ext.generate_agm(n, ordered_comms, bg, used)
    return trusted_graph(
        edges,
        n,
        labels=labels,
        metadata={
            "model": "agm",
            "n_communities": len(ordered_comms),
            "affiliation_strength": strength,
            "background_prob": bg,
            "seed": used,
        },
    )


def generate_overlapping_sbm(
    n_nodes: int,
    n_communities: int,
    *,
    avg_memberships: float = 2.0,
    affiliation_strength: float = 1.0,
    background_prob: float = 0.0,
    seed: int | None = None,
) -> Graph:
    """Synthetic overlapping-community graph via the AGM / BIGCLAM model.

    Assigns each of ``n_nodes`` nodes to ``avg_memberships`` communities in
    expectation among ``n_communities`` overlapping blocks with uniform
    ``affiliation_strength > 0`` and optional ``background_prob in [0, 1)``.
    """
    n = _check_int("n_nodes", n_nodes, minimum=0)
    k = _check_int("n_communities", n_communities, minimum=0)
    avg_m = _check_float("avg_memberships", avg_memberships)
    strength = _check_float("affiliation_strength", affiliation_strength)
    bg = _check_float("background_prob", background_prob)
    used = resolve_seed(seed)
    edges, labels = _ext.generate_overlapping_sbm(n, k, avg_m, strength, bg, used)
    return trusted_graph(
        edges,
        n,
        labels=labels,
        metadata={
            "model": "overlapping_sbm",
            "n_communities": k,
            "avg_memberships": avg_m,
            "affiliation_strength": strength,
            "background_prob": bg,
            "seed": used,
        },
    )
