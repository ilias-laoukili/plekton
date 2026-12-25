# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Edge scoring and graph sparsification (the ``sparsify`` engine).

Pure-Rust, multi-threaded (``rayon``), zero-copy over NumPy. Always available::

    import plekton
    from plekton import sparsify

    graph = plekton.generate_sbm(1_000, 4, 0.05, 0.002, seed=0)
    scores = sparsify.similarity_scores(graph, "jaccard")
    keep = sparsify.select_mask(graph, scores, "threshold", retention_ratio=0.5)
    sparse = graph.edge_subgraph(keep)   # same nodes, half the edges

Every function takes an undirected :class:`plekton.Graph` first, or an ``(E, 2)``
edge array with ``n_nodes=`` by keyword. Scores and masks are aligned with
``graph.edges``. See ``plekton-metrics`` / ``plekton-sparsify`` (Rust) for the
algorithms.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from plekton._graph import Graph, as_graph, check_weights, trusted_graph
from plekton._plekton import sparsify as _ext
from plekton._seed import resolve_seed
from plekton._validate import check_int

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy.typing as npt

__all__ = [
    "approx_effective_resistance",
    "disparity_filter_mask",
    "metric_backbone_mask",
    "select_mask",
    "similarity_scores",
    "spectral_sparsify",
    "spectral_sparsify_weights",
]


_NDIM_2 = 2


def _f64(values: npt.ArrayLike, *, name: str = "scores") -> np.ndarray:
    """Validate and coerce a 1-D real numeric vector to contiguous ``float64``."""
    arr = np.asarray(values)
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        msg = f"{name} must hold real numeric values, got dtype {arr.dtype}"
        raise TypeError(msg)
    if arr.ndim != 1:
        msg = f"{name} must be a 1-D array, got shape {arr.shape}"
        raise ValueError(msg)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _warn_unconverged(
    caller: str,
    *,
    unconverged_cols: int,
    projection_dim: int,
    max_cg_iters: int,
) -> None:
    msg = (
        f"{caller}: Jacobi-preconditioned CG did not converge on "
        f"{unconverged_cols}/{projection_dim} projected columns within "
        f"max_cg_iters={max_cg_iters}; raise max_cg_iters, raise cg_tol if it is below 1e-12, or "
        "narrow the range of the weights (double precision cannot resolve weight ratios beyond "
        "about 1e10, or 1e8 on large graphs)"
    )
    warnings.warn(msg, RuntimeWarning, stacklevel=3)


def similarity_scores(
    graph: Graph | npt.ArrayLike,
    metric: str,
    *,
    features: npt.ArrayLike | None = None,
    n_nodes: int | None = None,
) -> np.ndarray:
    """Per-edge similarity scores for ``metric``.

    ``metric`` is one of ``"jaccard"``, ``"adamic_adar"``, ``"degree_product"``,
    or ``"feature_cosine"``. ``feature_cosine`` uses ``features`` (a
    ``(n_nodes, F)`` matrix), by default ``graph.x``; the structural metrics
    ignore features. Returns ``float64[E]`` aligned with ``graph.edges``.
    """
    g = as_graph(graph, n_nodes, caller="sparsify.similarity_scores")
    feats = None
    if metric == "feature_cosine":
        source = g.x if features is None else features
        if source is None:
            msg = "sparsify.similarity_scores: feature_cosine needs features; the graph has no x"
            raise ValueError(msg)
        raw_feats = np.asarray(source)
        if raw_feats.dtype == np.bool_ or not (
            np.issubdtype(raw_feats.dtype, np.floating)
            or np.issubdtype(raw_feats.dtype, np.integer)
        ):
            msg = (
                "sparsify.similarity_scores: features must hold real numeric values, "
                f"got dtype {raw_feats.dtype}"
            )
            raise TypeError(msg)
        if raw_feats.ndim != _NDIM_2:
            msg = (
                "sparsify.similarity_scores: features must be a 2-D (n_nodes, F) matrix, "
                f"got shape {raw_feats.shape}"
            )
            raise ValueError(msg)
        with np.errstate(over="ignore"):
            feats = np.ascontiguousarray(raw_feats, dtype=np.float32)
        if not np.isfinite(feats).all():
            msg = "sparsify.similarity_scores: features must contain only finite values"
            raise ValueError(msg)
    return _ext.similarity_scores(g.edges, g.n_nodes, metric, feats)


@overload
def approx_effective_resistance(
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
) -> np.ndarray: ...


@overload
def approx_effective_resistance(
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
) -> tuple[np.ndarray, dict[str, Any]]: ...


def approx_effective_resistance(  # noqa: PLR0913 - graph, optional weights, JL & PCG solver controls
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
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Per-edge approximate effective resistance (Spielman-Srivastava).

    Uses Jacobi-preconditioned conjugate gradient on the (optionally weighted)
    graph Laplacian ``L_w = D_w - W``. When ``weights`` is ``None`` and
    ``graph`` carries ``graph.weights``, those positive edge conductances are
    used automatically.

    ``epsilon`` controls the Johnson-Lindenstrauss approximation error;
    ``max_dim`` optionally caps the projection dimension ``k``. The solver goes below
    ``cg_tol`` when weights are unequal, or the graph very large, so as not to miss a
    weak link. When ``return_diagnostics=True``, returns ``(scores, diagnostics)`` where
    ``diagnostics`` reports ``converged``, ``unconverged_cols``,
    ``max_iters_reached``, ``projection_dim``, and
    ``total_effective_resistance`` (``None`` when disconnected or ``n < 2``).
    When ``return_diagnostics=False``, emits a ``RuntimeWarning`` if any PCG
    column missed its accuracy target: too few ``max_cg_iters``, or weights whose
    ratio exceeds about ``1e10`` (``1e8`` on large graphs). A resistance spoiled by
    such weights is usually reported this way, not always.
    """
    iters = check_int("max_cg_iters", max_cg_iters, minimum=1)
    dim = None if max_dim is None else check_int("max_dim", max_dim, minimum=1)
    g = as_graph(graph, n_nodes, caller="sparsify.approx_effective_resistance")
    w = g.weights if weights is None else check_weights(weights, g.n_edges)
    scores, total_er, converged, unconverged, max_iters, k = (
        _ext.approx_effective_resistance_weighted(
            g.edges,
            g.n_nodes,
            w,
            epsilon,
            resolve_seed(seed),
            dim,
            iters,
            cg_tol,
        )
    )
    if return_diagnostics:
        return scores, {
            "converged": converged,
            "unconverged_cols": unconverged,
            "max_iters_reached": max_iters,
            "projection_dim": k,
            "total_effective_resistance": total_er,
        }
    if not converged:
        _warn_unconverged(
            "sparsify.approx_effective_resistance",
            unconverged_cols=unconverged,
            projection_dim=k,
            max_cg_iters=iters,
        )
    return scores


def select_mask(  # noqa: PLR0913 - the graph, the score, and the selection policy, which vary independently
    graph: Graph | npt.ArrayLike,
    scores: npt.ArrayLike,
    strategy: str,
    retention_ratio: float,
    *,
    keep_lowest: bool = False,
    min_per_node: int = 1,
    seed: int | None = None,
    guard: Literal["none", "isolates", "forest"] = "isolates",
    n_nodes: int | None = None,
) -> np.ndarray:
    """Select edges under ``strategy``; return a ``bool[E]`` keep-mask.

    ``strategy`` is one of ``"threshold"``, ``"degree_aware"``, or ``"sampled"``.
    ``scores`` are per-edge weights (from :func:`similarity_scores` or
    :func:`approx_effective_resistance`). Per-strategy parameters: ``keep_lowest``
    (threshold), ``min_per_node`` (degree_aware), ``seed`` (sampled; ``None``
    draws one).

    ``"sampled"`` draws edges without replacement, favouring high scores without
    reweighting; for true spectral sparsification with unbiased reweighting, use
    :func:`spectral_sparsify`.

    ``guard`` repairs the selection afterwards:

    - ``"none"``: keep the raw selection as is.
    - ``"isolates"`` (default): restore the highest-scoring incident edge for
      every node that would otherwise become isolated (does not preserve
      connectedness).
    - ``"forest"``: restore a maximum-score spanning forest across every
      connected component broken by the selection (Kruskal's algorithm with
      deterministic edge-index tie-breaking), preserving the exact number of
      connected components. May exceed ``retention_ratio`` when the requested
      budget is smaller than ``n_nodes - n_components``.
    """
    min_deg = check_int("min_per_node", min_per_node, minimum=0)
    resolved_seed = resolve_seed(seed) if (strategy == "sampled" or seed is not None) else 0
    g = as_graph(graph, n_nodes, caller="sparsify.select_mask")
    return _ext.select_mask(
        g.edges,
        g.n_nodes,
        _f64(scores, name="scores"),
        strategy,
        retention_ratio,
        keep_lowest,
        min_deg,
        resolved_seed,
        guard,
    )


@overload
def spectral_sparsify_weights(
    graph: Graph | npt.ArrayLike,
    retention_ratio: float,
    *,
    weights: npt.ArrayLike | None = None,
    mode: Literal["independent", "with_replacement"] = "independent",
    n_samples: int | None = None,
    epsilon: float = 0.3,
    seed: int | None = None,
    max_dim: int | None = None,
    max_cg_iters: int = 500,
    cg_tol: float = 1e-6,
    return_diagnostics: Literal[False] = False,
    n_nodes: int | None = None,
) -> tuple[np.ndarray, np.ndarray]: ...


@overload
def spectral_sparsify_weights(
    graph: Graph | npt.ArrayLike,
    retention_ratio: float,
    *,
    weights: npt.ArrayLike | None = None,
    mode: Literal["independent", "with_replacement"] = "independent",
    n_samples: int | None = None,
    epsilon: float = 0.3,
    seed: int | None = None,
    max_dim: int | None = None,
    max_cg_iters: int = 500,
    cg_tol: float = 1e-6,
    return_diagnostics: Literal[True],
    n_nodes: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]: ...


def spectral_sparsify_weights(  # noqa: PLR0913 - spectral mode + JL/PCG controls
    graph: Graph | npt.ArrayLike,
    retention_ratio: float,
    *,
    weights: npt.ArrayLike | None = None,
    mode: Literal["independent", "with_replacement"] = "independent",
    n_samples: int | None = None,
    epsilon: float = 0.3,
    seed: int | None = None,
    max_dim: int | None = None,
    max_cg_iters: int = 500,
    cg_tol: float = 1e-6,
    return_diagnostics: bool = False,
    n_nodes: int | None = None,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Spielman-Srivastava spectral sparsification returning ``(mask, kept_weights)``.

    Samples edges proportional to leverage ``w_e * R_eff(e)`` and reweights
    retained edges so that ``E[L_sparse] = L`` exactly. ``kept_weights`` is a
    1D ``float64`` array aligned with ``graph.edges[mask]``. An explicit
    ``n_samples`` (``mode="with_replacement"``) must be at least 1 and at most
    the larger of ``10**8`` and the edge count.
    """
    samples = None if n_samples is None else check_int("n_samples", n_samples, minimum=1)
    iters = check_int("max_cg_iters", max_cg_iters, minimum=1)
    dim = None if max_dim is None else check_int("max_dim", max_dim, minimum=1)
    g = as_graph(graph, n_nodes, caller="sparsify.spectral_sparsify_weights")
    w = g.weights if weights is None else check_weights(weights, g.n_edges)
    mask, kept_weights, converged, unconverged, max_iters, k = _ext.spectral_sparsify(
        g.edges,
        g.n_nodes,
        w,
        retention_ratio,
        mode,
        samples,
        epsilon,
        resolve_seed(seed),
        dim,
        iters,
        cg_tol,
    )
    if return_diagnostics:
        return (
            mask,
            kept_weights,
            {
                "converged": converged,
                "unconverged_cols": unconverged,
                "max_iters_reached": max_iters,
                "projection_dim": k,
            },
        )
    if not converged:
        _warn_unconverged(
            "sparsify.spectral_sparsify_weights",
            unconverged_cols=unconverged,
            projection_dim=k,
            max_cg_iters=iters,
        )
    return mask, kept_weights


def spectral_sparsify(  # noqa: PLR0913 - spectral mode + JL/PCG controls
    graph: Graph | npt.ArrayLike,
    retention_ratio: float,
    *,
    weights: npt.ArrayLike | None = None,
    mode: Literal["independent", "with_replacement"] = "independent",
    n_samples: int | None = None,
    epsilon: float = 0.3,
    seed: int | None = None,
    max_dim: int | None = None,
    max_cg_iters: int = 500,
    cg_tol: float = 1e-6,
    n_nodes: int | None = None,
) -> Graph:
    """Spielman-Srivastava spectral sparsification returning a weighted :class:`~plekton.Graph`.

    Preserves all nodes, labels, features, and selected ``edge_attrs`` while
    storing the unbiased reweighted positive weights on ``result.weights``.
    ``result.metadata["seed"]`` is the seed used, drawn when ``seed`` is ``None``.
    """
    g = as_graph(graph, n_nodes, caller="sparsify.spectral_sparsify")
    resolved = resolve_seed(seed)
    mask, kept_weights = spectral_sparsify_weights(
        g,
        retention_ratio,
        weights=weights,
        mode=mode,
        n_samples=n_samples,
        epsilon=epsilon,
        seed=resolved,
        max_dim=max_dim,
        max_cg_iters=max_cg_iters,
        cg_tol=cg_tol,
        return_diagnostics=False,
    )
    return trusted_graph(
        np.ascontiguousarray(g.edges[mask]),
        g.n_nodes,
        labels=g.labels,
        x=g.x,
        weights=kept_weights,
        directed=False,
        edge_attrs={k: np.ascontiguousarray(v[mask]) for k, v in g.edge_attrs.items()},
        metadata={"seed": resolved},
    )


@overload
def disparity_filter_mask(
    graph: Graph | npt.ArrayLike,
    alpha: float = 0.05,
    *,
    weights: npt.ArrayLike | None = None,
    correction: Literal["none", "bonferroni", "bh"] = "none",
    return_pvalues: Literal[False] = False,
    n_nodes: int | None = None,
) -> np.ndarray: ...


@overload
def disparity_filter_mask(
    graph: Graph | npt.ArrayLike,
    alpha: float = 0.05,
    *,
    weights: npt.ArrayLike | None = None,
    correction: Literal["none", "bonferroni", "bh"] = "none",
    return_pvalues: Literal[True],
    n_nodes: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


def disparity_filter_mask(
    graph: Graph | npt.ArrayLike,
    alpha: float = 0.05,
    *,
    weights: npt.ArrayLike | None = None,
    correction: Literal["none", "bonferroni", "bh"] = "none",
    return_pvalues: bool = False,
    n_nodes: int | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Disparity filter backbone mask for weighted undirected graphs.

    Implements Serrano, Boguñá & Vespignani (*PNAS* 106(16), 6483-6488, 2009,
    https://doi.org/10.1073/pnas.0808904106). Uses ``weights`` if provided,
    otherwise ``graph.weights``; raises ``ValueError`` if neither is supplied.

    ``correction`` selects multiple-testing adjustment: ``"none"`` (default),
    ``"bonferroni"``, or ``"bh"`` (Benjamini-Hochberg FDR). Edges are kept when
    ``adjusted_p < alpha`` (strict inequality, so degree-1 endpoints with
    ``p == 1.0`` are excluded even at ``alpha=1.0``). Set
    ``return_pvalues=True`` to return ``(mask, p_values, adjusted_p_values)``.
    """
    g = as_graph(graph, n_nodes, caller="sparsify.disparity_filter_mask")
    w = g.weights if weights is None else check_weights(weights, g.n_edges)
    if w is None:
        msg = (
            "sparsify.disparity_filter_mask requires positive edge weights "
            "(pass weights= or a weighted Graph)"
        )
        raise ValueError(msg)
    mask, p_values, adjusted_p_values = _ext.disparity_filter(
        g.edges,
        g.n_nodes,
        w,
        alpha,
        correction,
    )
    if return_pvalues:
        return mask, p_values, adjusted_p_values
    return mask


def metric_backbone_mask(
    graph: Graph | npt.ArrayLike,
    distances: npt.ArrayLike,
    *,
    epsilon: float = 1e-9,
    distances_are_similarity: bool = False,
    similarity_transform: Literal["linear", "inverse"] = "linear",
    n_nodes: int | None = None,
) -> np.ndarray:
    """Metric-backbone selection; return a ``bool[E]`` keep-mask.

    Keeps only shortest-path-preserving edges: the metric backbone of Simas, Correia
    & Rocha, *J. Complex Netw.* 9(6), cnab021 (2021),
    https://doi.org/10.1093/comnet/cnab021. ``distances``
    are per-edge weights; pass ``distances_are_similarity=True`` to feed raw
    similarity scores (inverted via ``similarity_transform="linear"`` for
    ``1 - s / s_max`` or ``"inverse"`` for Simas & Rocha's ``s_max / s - 1``,
    where zero similarity maps to ``+inf`` and is excluded from the backbone).
    ``epsilon`` is a relative tolerance: an edge of distance ``w`` is kept when
    ``w <= d + epsilon * w``, with ``d`` the shortest-path distance between its
    endpoints. With similarity scores it is ``w <= d + epsilon * max(w, 1)``: the
    rounding of ``s / s_max`` does not shrink with ``w``. The default only absorbs
    rounding.
    The retained fraction is determined by graph structure, not a ratio.
    """
    g = as_graph(graph, n_nodes, caller="sparsify.metric_backbone_mask")
    return _ext.metric_backbone_mask(
        g.edges,
        g.n_nodes,
        _f64(distances, name="distances"),
        epsilon,
        distances_are_similarity,
        similarity_transform,
    )
