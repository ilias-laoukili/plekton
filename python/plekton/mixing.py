# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Graphs with a mixing target per node attribute.

A zero-copy wrapper over the Rust generator (``plekton::mixing``). Each
attribute gets its own target: the share of ties joining two nodes of the same
category (``within``), or the share between every pair of categories
(``matrix``). Above the random rate the graph is homophilous on that attribute;
below it, heterophilous::

    from plekton import mixing_graph

    # Marriages: one partner each, inside the household, heterophilous on sex.
    graph = mixing_graph(
        6,
        attributes={"sex": ["female", "male"] * 3},
        groups=["h1"] * 6,
        degrees=[1] * 6,
        max_degree=1,
        mixing={"sex": {"within": 0.0}},
        seed=1,
    )
    graph.edges                     # read-only int64 array of shape (E, 2)
    graph.metadata["mixing"]["sex"]  # {"target": 0.0, "within": 0.0, "random": 0.5, "r": -1.0}

"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from plekton._graph import trusted_graph
from plekton._plekton import (
    generate_mixing_graph_json_py as generate_mixing_graph_json,
)
from plekton._plekton import (
    mixing_graph_native,
)
from plekton._seed import resolve_seed
from plekton._validate import check_int

if TYPE_CHECKING:  # pragma: no cover - typing only
    from plekton._graph import Graph

__all__ = ["generate_mixing_graph_json", "mixing_graph"]


def mixing_graph(  # noqa: PLR0913 - one keyword argument per field of MixingRequest
    nodes: int,
    *,
    attributes: dict[str, list[str]] | None = None,
    groups: list[str | None] | None = None,
    degrees: list[int] | None = None,
    mean_degree: float | None = None,
    degree_spread: float = 0.0,
    max_degree: int | None = None,
    mixing: dict[str, dict[str, Any]] | None = None,
    clustering: float | None = None,
    strength: dict[str, Any] | None = None,
    directed: bool = False,
    popularity_spread: float = 0.0,
    seed: int | None = None,
) -> Graph:
    """Generate a graph with per-attribute mixing targets.

    Returns a :class:`plekton.Graph`: undirected (each edge once, ``u < v``) or,
    with ``directed=True``, one row per arc. ``metadata`` holds the
    ``wanted_degree`` (the ``mean_degree`` asked for, or the mean of the ``degrees``
    above 0 once cut to ``max_degree`` and to the group),
    the realised ``mean_degree``, ``unmet_degrees`` (how many nodes in a group stay
    below the degree asked for), one ``mixing`` report per attribute (``target``,
    ``within``, ``random``, ``r``), the ``clustering`` report (its ``transitivity``
    is not measured above 20 000 nodes; ``metadata["metrics_skipped"]`` then says
    so) and the ``seed`` that ran. When no node can take a tie (no node at all,
    nobody to tie with, or every entry of ``degrees`` is ``0``), ``wanted_degree``
    and ``mean_degree`` are ``None``, with the reason in
    ``metadata["metrics_skipped"]``.

    ``mean_degree`` is the mean over the nodes that have someone to tie with; above
    what the groups and ``max_degree`` allow, it raises ``ValueError``. In a
    ``matrix``, a pair left out has share 0, so a category it never names takes no
    tie. A positive share for a category that no node has raises ``ValueError``.

    When ``strength`` is supplied, pass a dict
    ``{"mean": float, "spread": float, "same": {attr: float}}`` with ``mean`` in
    ``(0, 1)`` (``spread`` and ``same`` are optional); the per-edge tie strengths
    are stored in ``edge_attrs["strength"]``.
    """
    n = check_int("nodes", nodes, minimum=0)
    max_deg = None if max_degree is None else check_int("max_degree", max_degree, minimum=0)
    used = resolve_seed(seed)
    result: dict[str, Any] = mixing_graph_native(
        n,
        attributes=attributes,
        groups=groups,
        degrees=degrees,
        mean_degree=mean_degree,
        degree_spread=degree_spread,
        max_degree=max_deg,
        mixing=mixing,
        clustering=clustering,
        strength=strength,
        directed=directed,
        popularity_spread=popularity_spread,
        seed=used,
    )
    strengths = result.get("strengths")
    metadata: dict[str, Any] = {
        "wanted_degree": result["wanted_degree"],
        "mean_degree": result["mean_degree"],
        "unmet_degrees": result["unmet_degrees"],
        "mixing": result["mixing"],
        "clustering": result["clustering"],
        "seed": used,
    }
    if "metrics_skipped" in result:
        metadata["metrics_skipped"] = result["metrics_skipped"]
    return trusted_graph(
        result["edges"],
        n,
        directed=bool(result["directed"]),
        metadata=metadata,
        edge_attrs=None if strengths is None else {"strength": strengths},
    )
