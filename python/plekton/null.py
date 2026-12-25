# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Degree-preserving null models and Rayon-parallelised Monte Carlo significance tests.

Provides exact simple-graph configuration models (Erdős-Gallai + Havel-Hakimi +
Maslov-Sneppen mixing), degree-preserving rewiring, and thread-count-independent
deterministic Monte Carlo null distributions::

    import plekton
    from plekton import null

    g = plekton.generate_sbm(200, 4, 0.15, 0.01, seed=0)
    res = null.null_distribution(g, "adjusted_homophily", n_samples=200, seed=42)
    print(res["observed"], res["z_score"], res["p_greater"])
"""

from __future__ import annotations

import math
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

from plekton._graph import Graph, as_graph, node_labels, trusted_graph
from plekton._plekton import null as _ext
from plekton._seed import resolve_seed
from plekton._validate import check_int

_CUSTOM_BATCH_SIZE = 32

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Callable

    import numpy.typing as npt

__all__ = [
    "configuration_model_simple",
    "is_graphical",
    "null_distribution",
    "rewire_degree_preserving",
]

_LABEL_METRICS = frozenset(
    {"homophily", "node_homophily", "adjusted_homophily", "label_informativeness"},
)


def _check_object_degrees(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    if arr.ndim != 1:
        msg = f"degrees must be 1D, got shape {arr.shape}"
        raise ValueError(msg)
    vals = arr.tolist()
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            msg = f"degrees must be a 1D integer array, got element of type {type(v).__name__}"
            raise TypeError(msg)
        if int(v) < 0:
            msg = f"degrees must be non-negative, got {int(v)}"
            raise ValueError(msg)
    n = len(vals)
    if any(int(v) >= n for v in vals):
        return np.empty(0, dtype=np.int64), True
    return np.ascontiguousarray(vals, dtype=np.int64), False


def _check_degrees(degrees: npt.ArrayLike) -> tuple[np.ndarray, bool]:
    """Validate 1D non-negative integer degree sequence.

    Returns ``(int64_array, exceeded_n)``. If any non-negative entry is ``>= n``
    (including values ``>= 2**63`` that would overflow ``int64``), returns an
    empty placeholder with ``exceeded_n=True`` so callers never wrap ``uint64``
    to negative values.
    """
    arr = np.asarray(degrees)
    if arr.ndim == 1 and arr.size == 0 and not isinstance(degrees, np.ndarray):
        return np.empty(0, dtype=np.int64), False
    if arr.dtype == np.object_ and not isinstance(degrees, np.ndarray) and arr.ndim == 1:
        return _check_object_degrees(arr)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        msg = f"degrees must be a 1D integer array, got dtype {arr.dtype}"
        raise TypeError(msg)
    if arr.ndim != 1:
        msg = f"degrees must be 1D, got shape {arr.shape}"
        raise ValueError(msg)
    if arr.size == 0:
        return np.empty(0, dtype=np.int64), False
    if np.issubdtype(arr.dtype, np.unsignedinteger) and int(arr.max()) >= arr.shape[0]:
        return np.empty(0, dtype=np.int64), True
    out = np.ascontiguousarray(arr, dtype=np.int64)
    if int(np.min(out)) < 0:
        msg = f"degrees must be non-negative, got min {int(np.min(out))}"
        raise ValueError(msg)
    return out, False


def _check_nonneg_int(name: str, value: int | np.integer | None, *, minimum: int = 0) -> int | None:
    if value is None:
        return None
    return check_int(name, value, minimum=minimum)


def is_graphical(degrees: npt.ArrayLike) -> bool:
    """Return whether ``degrees`` is realisable by a simple undirected graph.

    Uses the exact Erdős-Gallai theorem in ``O(N log N)`` time.
    """
    degs, exceeded = _check_degrees(degrees)
    if exceeded:
        return False
    return bool(_ext.is_graphical(degs))


def configuration_model_simple(
    degrees: npt.ArrayLike,
    *,
    n_swaps: int | None = None,
    seed: int | None = None,
) -> Graph:
    """Sample a simple undirected graph realising ``degrees`` exactly.

    Validates graphicability via :func:`is_graphical` before allocating edges,
    builds a simple realisation via Havel-Hakimi, and mixes uniformly via
    Maslov-Sneppen double-edge swaps (``10 * E`` swap attempts by default, at
    most ``max(10**8, 1000 * E)``).
    """
    degs, exceeded = _check_degrees(degrees)
    swaps = _check_nonneg_int("n_swaps", n_swaps, minimum=0)
    resolved = resolve_seed(seed)
    if exceeded:
        msg = "invalid parameter: degree sequence is not graphical (degree >= n_nodes)"
        raise ValueError(msg)
    edges = _ext.configuration_model_simple(degs, swaps, resolved)
    return trusted_graph(
        edges,
        int(degs.shape[0]),
        metadata={"model": "configuration_model_simple", "seed": resolved},
    )


def rewire_degree_preserving(
    graph: Graph | npt.ArrayLike,
    *,
    n_swaps: int | None = None,
    seed: int | None = None,
    n_nodes: int | None = None,
) -> Graph:
    """Rewire an undirected graph while preserving every node's exact degree.

    Applies Maslov-Sneppen double-edge swaps (S. Maslov & K. Sneppen, *Science*
    296(5569), 910-913, 2002, https://doi.org/10.1126/science.1065103), keeping
    the graph simple (no self-loops or parallel edges). Node labels and features
    are preserved; edge weights and per-edge attributes are dropped.
    ``n_swaps`` counts swap attempts: ``10 * E`` by default, at most
    ``max(10**8, 1000 * E)``.
    """
    g = as_graph(graph, n_nodes, caller="null.rewire_degree_preserving")
    swaps = _check_nonneg_int("n_swaps", n_swaps, minimum=0)
    resolved = resolve_seed(seed)
    edges = _ext.rewire_degree_preserving(g.n_nodes, g.edges, swaps, resolved)
    return trusted_graph(
        edges,
        g.n_nodes,
        labels=g.labels,
        x=g.x,
        metadata={"seed": resolved},
    )


def _coerce_scalar(value: float | None) -> float | None:
    if value is None:
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def null_distribution(
    graph: Graph | npt.ArrayLike,
    metric: str | Callable[[Graph], float | None],
    *,
    n_samples: int = 1000,
    n_swaps: int | None = None,
    labels: npt.ArrayLike | None = None,
    seed: int | None = None,
    n_nodes: int | None = None,
) -> dict[str, Any]:
    """Compute a degree-preserving Monte Carlo null distribution for ``metric``.

    ``metric`` may be either a built-in Rust metric name (``"clustering"``,
    ``"transitivity"``, ``"assortativity"``, ``"homophily"``,
    ``"node_homophily"``, ``"adjusted_homophily"``, ``"label_informativeness"``)
    — evaluated 100 % in Rust across Rayon threads — or an arbitrary Python
    callable ``metric(g: Graph) -> float | None`` (whose null graphs are still
    rewired in parallel in Rust/Rayon).

    Because Maslov-Sneppen rewiring is unweighted, any ``weights`` or
    ``edge_attrs`` on ``graph`` are dropped for both the observed graph and all
    null replicas when evaluating a custom callable (with a ``RuntimeWarning``),
    ensuring an apples-to-apples comparison.

    Replica ``r`` draws from stream ``r`` of ``ChaCha8Rng::seed_from_u64(seed)``,
    so results are bit-identical regardless of ``RAYON_NUM_THREADS``.
    ``n_swaps`` applies to each replica, with the default and the ceiling of
    :func:`rewire_degree_preserving`.

    Returns a dictionary containing:
    ``observed``, ``samples`` (``float64[n_samples]``, ``NaN`` where undefined),
    ``n_valid``, ``mean``, ``std`` (``ddof=1``), ``z_score`` (``None`` if
    ``std == 0``), ``p_two_sided``, ``p_greater``, ``p_less``, and ``seed``.
    """
    g = as_graph(graph, n_nodes, caller="null.null_distribution")
    checked_samples = check_int("n_samples", n_samples, minimum=1)
    swaps = _check_nonneg_int("n_swaps", n_swaps, minimum=0)
    resolved = resolve_seed(seed)

    if isinstance(metric, str):
        lbls = (
            node_labels(g, labels, caller="null.null_distribution")
            if metric in _LABEL_METRICS or labels is not None
            else None
        )
        return _ext.null_distribution(
            g.n_nodes,
            g.edges,
            lbls,
            metric,
            checked_samples,
            swaps,
            resolved,
        )

    if not callable(metric):
        msg = (
            "null.null_distribution: metric must be a built-in metric name or callable, "
            f"got {type(metric).__name__}"
        )
        raise TypeError(msg)

    if g.weights is not None or g.edge_attrs:
        msg = (
            "null.null_distribution: Maslov-Sneppen rewiring is unweighted; dropping "
            "weights/edge_attrs on both the observed graph and null replicas for "
            "an apples-to-apples comparison"
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=2)

    lbls_opt = (
        g.labels if labels is None else node_labels(g, labels, caller="null.null_distribution")
    )
    obs_graph = trusted_graph(g.edges, g.n_nodes, labels=lbls_opt, x=g.x)
    observed = _coerce_scalar(metric(obs_graph))
    sample_vals: list[float | None] = []
    done = 0
    while done < checked_samples:
        take = min(checked_samples - done, _CUSTOM_BATCH_SIZE)
        batch_edges = _ext.rewire_degree_preserving_batch(
            g.n_nodes,
            g.edges,
            take,
            swaps,
            resolved,
            done,
        )
        sample_vals.extend(
            _coerce_scalar(metric(trusted_graph(e, g.n_nodes, labels=lbls_opt, x=g.x)))
            for e in batch_edges
        )
        done += take
    return _ext.summarise_samples(observed, sample_vals, resolved)
