# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Structural graph metrics (wrapping ``plekton-metrics``).

Every function takes a :class:`plekton.Graph` first. An ``(E, 2)`` edge array is
also accepted when ``n_nodes`` is passed by keyword; it is validated like a
``Graph`` (no ``(2, E)`` layout, no edge in both directions, ids in range,
integer dtype). Metrics that are mathematically undefined or skipped above a
size threshold return ``None`` rather than fabricating ``0.0``::

    import plekton

    graph = plekton.generate_sbm(500, 4, 0.1, 0.01, seed=0)
    plekton.metrics.homophily(graph)       # uses graph.labels
    plekton.metrics.degree_summary(graph)  # {"mean", "max", "p50", "p90", "p99", "gini"}

The exception is ``evaluate_generation``: it takes two lists of graphs, reference
and generated (by any generator), and compares them metric by metric.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from plekton._graph import Graph, as_graph, check_weights, node_labels
from plekton._plekton import metrics as _ext
from plekton._seed import resolve_seed
from plekton._validate import check_float, check_int
from plekton.sparsify import approx_effective_resistance as _approx_er

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Sequence

    import numpy.typing as npt

__all__ = [
    "adjusted_homophily",
    "assortativity",
    "attribute_mixing",
    "clustering",
    "components",
    "degree_ks",
    "degree_summary",
    "density",
    "dirichlet_energy",
    "evaluate_generation",
    "homophily",
    "label_informativeness",
    "node_homophily",
    "total_effective_resistance",
    "transitivity",
]


def homophily(
    graph: Graph | npt.ArrayLike,
    *,
    labels: npt.ArrayLike | None = None,
    n_nodes: int | None = None,
) -> float | None:
    """Edge homophily (fraction of intra-community edges), or ``None`` without edges.

    Defined for any labelling, a single community included (every edge then stays
    inside it: ``1.0``). ``labels`` defaults to ``graph.labels``; a graph without
    labels raises ``ValueError``, since there is nothing to measure. Directed graphs
    count arcs.
    """
    g = as_graph(graph, n_nodes, caller="metrics.homophily", allow_directed=True)
    val: float | None = _ext.homophily(g.edges, node_labels(g, labels, caller="metrics.homophily"))
    return val


def node_homophily(
    graph: Graph | npt.ArrayLike,
    *,
    labels: npt.ArrayLike | None = None,
    n_nodes: int | None = None,
) -> float | None:
    """Mean per-node fraction of same-label neighbours (excluding isolates), or ``None``.

    ``labels`` defaults to ``graph.labels``; raises ``ValueError`` if neither is supplied.
    """
    g = as_graph(graph, n_nodes, caller="metrics.node_homophily")
    lbls = node_labels(g, labels, caller="metrics.node_homophily")
    val: float | None = _ext.node_homophily(g.n_nodes, g.edges, lbls)
    return val


def adjusted_homophily(
    graph: Graph | npt.ArrayLike,
    *,
    labels: npt.ArrayLike | None = None,
    n_nodes: int | None = None,
) -> float | None:
    """Degree-adjusted homophily (Platonov et al., *NeurIPS* 2023), or ``None``.

    Defined as ``(h_edge - sum_c p_c^2) / (1 - sum_c p_c^2)`` where ``p_c = D_c / (2E)``
    is the degree share of class ``c`` (DOI: ``10.52202/075280-0025``). Returns ``None``
    when edgeless or when all incident nodes share a single label.
    """
    g = as_graph(graph, n_nodes, caller="metrics.adjusted_homophily")
    lbls = node_labels(g, labels, caller="metrics.adjusted_homophily")
    val: float | None = _ext.adjusted_homophily(g.edges, lbls)
    return val


def label_informativeness(
    graph: Graph | npt.ArrayLike,
    *,
    labels: npt.ArrayLike | None = None,
    n_nodes: int | None = None,
) -> float | None:
    """Label informativeness ``I(y_u; y_v) / H(y)`` (Platonov et al., *NeurIPS* 2023), or ``None``.

    Measures how much information a neighbour's label conveys about a node's label
    on undirected edges (DOI: ``10.52202/075280-0025``). Returns ``None`` when
    edgeless or when the endpoint label entropy ``H(y)`` is zero.
    """
    g = as_graph(graph, n_nodes, caller="metrics.label_informativeness")
    lbls = node_labels(g, labels, caller="metrics.label_informativeness")
    val: float | None = _ext.label_informativeness(g.edges, lbls)
    return val


def dirichlet_energy(
    graph: Graph | npt.ArrayLike,
    *,
    features: npt.ArrayLike | None = None,
    weights: npt.ArrayLike | None = None,
    normalized: bool = False,
    n_nodes: int | None = None,
) -> float | None:
    """Dirichlet energy ``tr(X^T L_w X)`` (or ``tr(X^T L_sym X)``) of node features.

    Uses ``features`` if supplied, otherwise ``graph.x`` (1D ``(N,)`` or 2D ``(N, F)``
    finite numeric arrays), and ``weights`` if supplied, otherwise ``graph.weights``.
    Returns ``None`` on an edgeless graph rather than fabricating ``0.0``.
    """
    g = as_graph(graph, n_nodes, caller="metrics.dirichlet_energy")
    source = g.x if features is None else features
    if source is None:
        msg = "metrics.dirichlet_energy: features are required; the graph has no x"
        raise ValueError(msg)
    raw = np.asarray(source)
    if not (np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer)):
        msg = f"metrics.dirichlet_energy: features must be a real numeric array (not {raw.dtype})"
        raise TypeError(msg)
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2:  # noqa: PLR2004 - feature matrix must be 1D or 2D
        msg = f"metrics.dirichlet_energy: expected 1D or 2D features, got shape {arr.shape}"
        raise ValueError(msg)
    feats = np.ascontiguousarray(arr, dtype=np.float64)
    w = g.weights if weights is None else check_weights(weights, g.n_edges)
    val: float | None = _ext.dirichlet_energy(g.n_nodes, g.edges, w, feats, normalized)
    return val


@overload
def total_effective_resistance(
    graph: Graph | npt.ArrayLike,
    *,
    weights: npt.ArrayLike | None = None,
    epsilon: float = 0.3,
    seed: int | None = None,
    max_dim: int | None = None,
    max_cg_iters: int = 500,
    cg_tol: float = 1e-6,
    return_diagnostics: Literal[False] = False,
    n_nodes: int | None = None,
) -> float | None: ...


@overload
def total_effective_resistance(
    graph: Graph | npt.ArrayLike,
    *,
    weights: npt.ArrayLike | None = None,
    epsilon: float = 0.3,
    seed: int | None = None,
    max_dim: int | None = None,
    max_cg_iters: int = 500,
    cg_tol: float = 1e-6,
    return_diagnostics: Literal[True],
    n_nodes: int | None = None,
) -> tuple[float | None, dict[str, Any]]: ...


def total_effective_resistance(  # noqa: PLR0913 - graph, optional weights, JL & PCG controls
    graph: Graph | npt.ArrayLike,
    *,
    weights: npt.ArrayLike | None = None,
    epsilon: float = 0.3,
    seed: int | None = None,
    max_dim: int | None = None,
    max_cg_iters: int = 500,
    cg_tol: float = 1e-6,
    return_diagnostics: bool = False,
    n_nodes: int | None = None,
) -> float | tuple[float | None, dict[str, Any]] | None:
    """Approximate total effective resistance (Kirchhoff index) ``R_tot = n * tr(L_w^+)``.

    Measures global over-squashing / electrical connectivity (Black et al., *ICML* 2023,
    PMLR 202, https://proceedings.mlr.press/v202/black23a.html) via the same
    nullspace-projected Jacobi-PCG Johnson-Lindenstrauss estimator as
    :func:`plekton.sparsify.approx_effective_resistance`. Returns ``None`` when
    the graph is disconnected or has fewer than 2 nodes (where ``R_tot`` is infinite
    or undefined), never fabricating ``0.0``.
    """
    g = as_graph(graph, n_nodes, caller="metrics.total_effective_resistance")
    w = g.weights if weights is None else check_weights(weights, g.n_edges)
    eps = check_float("epsilon", epsilon, strictly_positive=True)
    tol = check_float("cg_tol", cg_tol, strictly_positive=True)
    iters = check_int("max_cg_iters", max_cg_iters, minimum=1)
    dim = None if max_dim is None else check_int("max_dim", max_dim, minimum=1)
    resolved = resolve_seed(seed)

    # Disconnected graphs and graphs with < 2 nodes have undefined / infinite R_tot;
    # short-circuit in O(V + E) so we never waste JL+CG work or emit spurious warnings.
    if g.n_nodes < 2 or _ext.components(g.n_nodes, g.edges) != 1:  # noqa: PLR2004 - pair needs 2 nodes
        if return_diagnostics:
            return None, {
                "converged": True,
                "unconverged_cols": 0,
                "max_iters_reached": 0,
                "projection_dim": 0,
                "total_effective_resistance": None,
            }
        return None

    _, diag = _approx_er(
        g,
        weights=w,
        epsilon=eps,
        seed=resolved,
        max_dim=dim,
        max_cg_iters=iters,
        cg_tol=tol,
        return_diagnostics=True,
    )
    val: float | None = diag["total_effective_resistance"]
    if return_diagnostics:
        return val, diag
    if not diag["converged"]:
        msg = (
            "metrics.total_effective_resistance: Jacobi-preconditioned CG did not converge on "
            f"{diag['unconverged_cols']}/{diag['projection_dim']} projected columns within "
            f"max_cg_iters={iters}; raise max_cg_iters, raise cg_tol if it is below 1e-12, or "
            "narrow the range of the weights (double precision cannot resolve weight ratios beyond "
            "about 1e10, or 1e8 on large graphs)"
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return val


def attribute_mixing(
    graph: Graph | npt.ArrayLike,
    *,
    labels: npt.ArrayLike | None = None,
    n_nodes: int | None = None,
) -> dict[str, Any] | None:
    """Attribute mixing ``{"within", "random", "r"}``, or ``None`` if edgeless.

    ``labels`` defaults to ``graph.labels``. Directed graphs count arcs.
    """
    g = as_graph(graph, n_nodes, caller="metrics.attribute_mixing", allow_directed=True)
    lbls = node_labels(g, labels, caller="metrics.attribute_mixing")
    val: dict[str, Any] | None = _ext.attribute_mixing(g.edges, lbls)
    return val


def clustering(graph: Graph | npt.ArrayLike, *, n_nodes: int | None = None) -> float | None:
    """Mean local clustering coefficient, or ``None`` above the size threshold or without nodes.

    A node of degree below 2 counts ``0.0``, so a graph with nodes but no edges gives ``0.0``.
    """
    g = as_graph(graph, n_nodes, caller="metrics.clustering")
    val: float | None = _ext.clustering(g.n_nodes, g.edges)
    return val


def transitivity(graph: Graph | npt.ArrayLike, *, n_nodes: int | None = None) -> float | None:
    """Global transitivity (3 * triangles / open_triplets).

    ``None`` if undefined, or above 20,000 nodes.
    """
    g = as_graph(graph, n_nodes, caller="metrics.transitivity")
    val: float | None = _ext.transitivity(g.n_nodes, g.edges)
    return val


def assortativity(graph: Graph | npt.ArrayLike, *, n_nodes: int | None = None) -> float | None:
    """Newman's degree assortativity r, or ``None`` if edgeless or regular."""
    g = as_graph(graph, n_nodes, caller="metrics.assortativity")
    val: float | None = _ext.assortativity(g.n_nodes, g.edges)
    return val


def components(graph: Graph | npt.ArrayLike, *, n_nodes: int | None = None) -> int:
    """Count connected components, isolated nodes included."""
    g = as_graph(graph, n_nodes, caller="metrics.components")
    return int(_ext.components(g.n_nodes, g.edges))


def density(graph: Graph | npt.ArrayLike, *, n_nodes: int | None = None) -> float | None:
    """Undirected graph density ``2E / (N * (N - 1))``, or ``None`` below two nodes.

    With fewer than two nodes no pair can be an edge, so there is no fraction to report.
    """
    g = as_graph(graph, n_nodes, caller="metrics.density")
    val: float | None = _ext.density(g.n_nodes, g.n_edges)
    return val


def degree_summary(
    graph: Graph | npt.ArrayLike,
    *,
    n_nodes: int | None = None,
) -> dict[str, Any] | None:
    """Degree summary: ``{"mean", "max", "p50", "p90", "p99", "gini"}``."""
    g = as_graph(graph, n_nodes, caller="metrics.degree_summary")
    val: dict[str, Any] | None = _ext.degree_summary(g.n_nodes, g.edges)
    return val


def degree_ks(
    graph_a: Graph | npt.ArrayLike,
    graph_b: Graph | npt.ArrayLike,
    *,
    n_nodes_a: int | None = None,
    n_nodes_b: int | None = None,
) -> float | None:
    """Two-sample KS distance in ``[0, 1]`` between two graphs' degree distributions."""
    a = as_graph(graph_a, n_nodes_a, caller="metrics.degree_ks")
    b = as_graph(graph_b, n_nodes_b, caller="metrics.degree_ks")
    val: float | None = _ext.degree_ks(a.n_nodes, a.edges, b.n_nodes, b.edges)
    return val


_MIN_GRID_POINTS = 2


def _ks_and_w1(a: list[float], b: list[float]) -> tuple[float | None, float | None]:
    """Exact 1D two-sample KS statistic and Wasserstein-1 distance in pure NumPy."""
    if not a or not b:
        return None, None
    xa = np.sort(np.asarray(a, dtype=np.float64))
    xb = np.sort(np.asarray(b, dtype=np.float64))
    grid = np.sort(np.concatenate([xa, xb]))
    cdf_a = np.searchsorted(xa, grid, side="right") / float(xa.size)
    cdf_b = np.searchsorted(xb, grid, side="right") / float(xb.size)
    ks = float(np.max(np.abs(cdf_a - cdf_b)))
    if grid.size < _MIN_GRID_POINTS:
        return ks, 0.0
    w1 = float(np.sum(np.abs(cdf_a[:-1] - cdf_b[:-1]) * np.diff(grid)))
    return ks, w1


def _graph_fingerprint(g: Graph) -> tuple[Any, ...]:
    """Permutation-invariant structural fingerprint (size, degrees, 2-hop degrees, labels)."""
    degs = (
        np.bincount(g.edges.ravel(), minlength=g.n_nodes)
        if g.n_edges > 0
        else np.zeros(g.n_nodes, dtype=np.int64)
    )
    two_hop = np.zeros(g.n_nodes, dtype=np.int64)
    if g.n_edges > 0:
        u = g.edges[:, 0]
        v = g.edges[:, 1]
        np.add.at(two_hop, u, degs[v])
        np.add.at(two_hop, v, degs[u])
    node_sig = sorted(
        (
            int(degs[i]),
            int(two_hop[i]),
            None if g.labels is None else int(g.labels[i]),
        )
        for i in range(g.n_nodes)
    )
    return (g.n_nodes, g.n_edges, tuple(node_sig))


def _collect_corpus_metrics(corpus: Sequence[Graph]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {
        "density": [],
        "mean_degree": [],
        "clustering": [],
        "transitivity": [],
        "assortativity": [],
        "homophily": [],
    }
    for g in corpus:
        if g.n_nodes > 0:
            out["mean_degree"].append(2.0 * g.n_edges / g.n_nodes)
        for name, val in (
            ("density", density(g)),
            ("clustering", clustering(g)),
            ("transitivity", transitivity(g)),
            ("assortativity", assortativity(g)),
            ("homophily", homophily(g) if g.labels is not None else None),
        ):
            if val is not None:
                out[name].append(val)
    return out


def evaluate_generation(
    real_graphs: Sequence[Graph],
    generated_graphs: Sequence[Graph],
) -> dict[str, Any]:
    """Evaluate generated graphs against reference graphs, metric by metric.

    Works with the undirected output of any generator, in pure NumPy (a directed
    graph raises :class:`ValueError`). Compares distributions of
    ``density``, ``mean_degree``, ``clustering``, ``transitivity``,
    ``assortativity``, and (when labelled) ``homophily`` via exact 1D two-sample
    KS and Wasserstein-1 distances, plus ``uniqueness`` and ``novelty`` based on
    a permutation-invariant degree + 2-hop + label multiset fingerprint.
    """
    real = list(real_graphs)
    gen = list(generated_graphs)
    if not real or not gen:
        msg = "evaluate_generation requires non-empty real_graphs and generated_graphs"
        raise ValueError(msg)

    real_m = _collect_corpus_metrics(real)
    gen_m = _collect_corpus_metrics(gen)

    summary: dict[str, Any] = {}
    for key in real_m:
        ks, w1 = _ks_and_w1(real_m[key], gen_m[key])
        summary[key] = {
            "real_mean": float(np.mean(real_m[key])) if real_m[key] else None,
            "generated_mean": float(np.mean(gen_m[key])) if gen_m[key] else None,
            "ks": ks,
            "wasserstein1": w1,
        }

    real_fps = {_graph_fingerprint(g) for g in real}
    gen_fps = [_graph_fingerprint(g) for g in gen]
    uniqueness = len(set(gen_fps)) / float(len(gen_fps))
    novelty = sum(fp not in real_fps for fp in gen_fps) / float(len(gen_fps))

    return {
        "n_real": len(real),
        "n_generated": len(gen),
        "uniqueness": uniqueness,
        "novelty": novelty,
        "metrics": summary,
    }
