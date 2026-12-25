# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Blockmodel estimation and community detection (wrapping ``plekton-fit``).

Every function takes an undirected :class:`plekton.Graph` first, or an ``(E, 2)``
edge array with ``n_nodes=`` by keyword. Example::

    import plekton

    graph = plekton.generate_sbm(200, 4, 0.2, 0.01, seed=0)
    fitted = plekton.fit.fit_blockmodel(graph)            # partition: graph.labels
    regenerated = plekton.generate_sbm_from_fit(
        200, fitted["block_sizes"], fitted["b_matrix"], theta=fitted["theta"], seed=1
    )
    detected = plekton.fit.fit_blockmodel(graph, labels="detect", seed=2)

"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from plekton._graph import Graph, as_graph, node_labels
from plekton._plekton import fit as _ext
from plekton._seed import resolve_seed
from plekton._validate import check_int

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy as np
    import numpy.typing as npt

__all__ = [
    "fit_blockmodel",
    "fit_bter",
    "label_propagation",
    "overlapping_communities",
]

# The detector seed is unused for a declared partition; the binding still takes one.
_UNUSED_SEED = 0


def fit_blockmodel(
    graph: Graph | npt.ArrayLike,
    *,
    labels: npt.ArrayLike | Literal["detect"] | None = None,
    attribute: str = "labels",
    seed: int | None = None,
    max_rounds: int = 30,
    n_nodes: int | None = None,
) -> dict[str, Any]:
    """Estimate DC-SBM parameters (block sizes, K×K mixing matrix, per-node θ).

    The partition is never inferred silently:

    * ``labels=None`` (default) fits ``graph.labels``, a declared partition, and
      raises if the graph carries none;
    * an array fits that declared partition (``attribute`` names its source);
    * ``labels="detect"`` runs seeded label propagation first and records
      ``provenance="detected"``. ``seed=None`` draws a seed, and the result's
      ``"seed"`` is the one that ran.

    ``seed`` only applies to ``labels="detect"``.

    Blocks are numbered ``0..K-1`` in the order their label first appears among the nodes, not
    by label value. In the result, ``labels[i]`` is the block of node ``i`` of the input graph,
    and ``block_sizes`` and ``b_matrix`` follow the block numbers. ``theta`` is grouped by block,
    as :func:`plekton.generate_sbm_from_fit` expects: block 0 first, and the nodes of a block by
    increasing id. ``theta[j]`` belongs to node ``order[j]`` with
    ``order = np.argsort(fitted["labels"], kind="stable")``, and node ``j`` of a regenerated graph
    stands for that same node.

    ``b_matrix`` goes with ``theta``: together they give back the observed number of edges of each
    block pair on average. Alone, ``b_matrix`` can give too many when degrees are uneven (14 % more
    on a graph with large hubs); a plain SBM or :func:`plekton.generate_csbm` needs the density of
    each block pair instead.

    No probability exceeds 1, which has two effects when degrees are very uneven:

    * a block pair can come back with fewer edges, when it is dense or when its links belong to
      the small nodes of a block whose hub is linked elsewhere;
    * very large hubs come back smaller, and the other nodes take up the difference. On a star
      with 99 leaves, the hub has 66 links on average and a leaf 1.3.
    """
    rounds_val = check_int("max_rounds", max_rounds, minimum=0)
    g = as_graph(graph, n_nodes, caller="fit.fit_blockmodel")
    if isinstance(labels, str):
        if labels != "detect":
            msg = f"labels must be an array, None (use graph.labels) or 'detect', got {labels!r}"
            raise ValueError(msg)
        used = resolve_seed(seed)
        detected: dict[str, Any] = _ext.fit_blockmodel(
            g.edges,
            g.n_nodes,
            None,
            attribute,
            used,
            rounds_val,
        )
        detected["seed"] = used
        return detected
    if seed is not None:
        msg = "fit.fit_blockmodel: seed only applies to labels='detect'"
        raise ValueError(msg)
    declared = node_labels(
        g,
        labels,
        caller="fit.fit_blockmodel",
        hint="pass labels=..., or labels='detect' to run label propagation",
    )
    result: dict[str, Any] = _ext.fit_blockmodel(
        g.edges,
        g.n_nodes,
        declared,
        attribute,
        _UNUSED_SEED,
        rounds_val,
    )
    result["seed"] = None
    return result


def label_propagation(
    graph: Graph | npt.ArrayLike,
    *,
    seed: int | None = None,
    max_rounds: int = 30,
    n_nodes: int | None = None,
) -> tuple[np.ndarray, bool]:
    """Asynchronous seeded label propagation; returns ``(labels [N], converged)``.

    ``seed=None`` draws a seed; pass one explicitly to reproduce the result.
    """
    rounds_val = check_int("max_rounds", max_rounds, minimum=0)
    g = as_graph(graph, n_nodes, caller="fit.label_propagation")
    lbls, converged = _ext.label_propagation(g.edges, g.n_nodes, resolve_seed(seed), rounds_val)
    return lbls, bool(converged)


def overlapping_communities(
    graph: Graph | npt.ArrayLike,
    *,
    seed: int | None = None,
    rounds: int = 100,
    threshold: float = 0.2,
    n_nodes: int | None = None,
) -> list[list[int]]:
    """Detect overlapping communities via SLPA (Xie, Szymanski & Liu, 2011).

    ``seed=None`` draws a seed; pass one explicitly to reproduce the result.
    Every one of the ``rounds`` runs, so the count is refused above 1,000,000.
    """
    rounds_val = check_int("rounds", rounds, minimum=0)
    g = as_graph(graph, n_nodes, caller="fit.overlapping_communities")
    result: list[list[int]] = _ext.overlapping_communities(
        g.edges,
        g.n_nodes,
        resolve_seed(seed),
        rounds_val,
        threshold,
    )
    return result


def fit_bter(
    graph: Graph | npt.ArrayLike,
    *,
    n_nodes: int | None = None,
) -> dict[str, Any]:
    """Estimate BTER parameters (degree distribution and mean clustering by degree).

    Measures the exact empirical ``degree_counts`` and per-degree mean local
    clustering ``clustering_by_degree`` (C. Seshadhri, T. G. Kolda & A. Pinar,
    *Phys. Rev. E* 85, 056109, 2012, https://doi.org/10.1103/PhysRevE.85.056109).
    The returned dictionary can be passed directly to
    :func:`plekton.generate_bter_from_fit`.
    """
    g = as_graph(graph, n_nodes, caller="fit.fit_bter")
    fitted: dict[str, Any] = _ext.fit_bter(g.edges, g.n_nodes)
    return fitted
