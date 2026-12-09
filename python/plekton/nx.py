# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""NetworkX converters for ``plekton``.

:func:`to_networkx` turns a :class:`plekton.Graph`, or any canonical
``plekton.graph/v1`` or ``v2`` JSON document, into a NetworkX graph (without requiring
PyTorch), and :func:`networkx_to_json` is the inverse: nodes whose ids are not
already ``0 .. n-1`` are numbered so, each keeping its NetworkX id in
``original_id``.

Requires::

    pip install plekton[networkx]

Quick start
-----------
>>> import plekton
>>> from plekton.nx import to_networkx, networkx_to_json
>>> graph = to_networkx(plekton.generate_sbm(500, 5, 0.3, 0.02, seed=0))
>>> graph_json = networkx_to_json(graph)
"""

from __future__ import annotations

import json
import operator
from typing import Any

import networkx as nx
import numpy as np

from plekton._generators import HOMOPHILY_WITHOUT_EDGES
from plekton._graph import (
    _INT64_MAX,
    _PKG_VERSION,
    Graph,
    require_undirected_plain,
    thaw_metadata,
)
from plekton._graph_io import GraphInput, coerce_graph_dict

# The reason the Rust JSON writer records for a graph without nodes, word for word.
_NO_NODE_TO_AVERAGE = "undefined here: the graph has no nodes, so there is no mean to take"


def _graph_to_networkx(
    graph: Graph,
    *,
    directed: bool,
    drop_edge_attrs: bool,
) -> nx.Graph:
    """Convert an in-memory ``plekton.Graph`` directly without a JSON round-trip."""
    if graph.directed and not directed:
        require_undirected_plain(
            graph,
            target="to_networkx",
            verb="converted",
            drop_edge_attrs=drop_edge_attrs,
        )
    elif graph.edge_attrs and not drop_edge_attrs:
        names = ", ".join(sorted(graph.edge_attrs))
        msg = (
            f"to_networkx does not carry edge attributes ({names}); pass "
            "drop_edge_attrs=True to convert without them"
        )
        raise ValueError(msg)

    out: nx.Graph = nx.DiGraph() if directed else nx.Graph()
    out.graph.update(thaw_metadata(graph.metadata))

    labels_list: list[int] | None = None if graph.labels is None else graph.labels.tolist()
    x_list: list[list[float]] | None = None if graph.x is None else graph.x.tolist()
    if x_list is not None:
        if labels_list is None:
            out.add_nodes_from((node_id, {"features": row}) for node_id, row in enumerate(x_list))
        else:
            out.add_nodes_from(
                (node_id, {"community": lbl, "features": row})
                for node_id, (lbl, row) in enumerate(zip(labels_list, x_list, strict=True))
            )
    elif labels_list is None:
        out.add_nodes_from(range(graph.n_nodes))
    else:
        out.add_nodes_from((node_id, {"community": lbl}) for node_id, lbl in enumerate(labels_list))

    edge_rows = graph.edges.tolist()
    if graph.weights is None:
        out.add_edges_from(edge_rows)
        if directed and not graph.directed:
            out.add_edges_from((dst, src) for src, dst in edge_rows)
    else:
        weights_list = graph.weights.tolist()
        out.add_edges_from(
            (src, dst, {"weight": w}) for (src, dst), w in zip(edge_rows, weights_list, strict=True)
        )
        if directed and not graph.directed:
            out.add_edges_from(
                (dst, src, {"weight": w})
                for (src, dst), w in zip(edge_rows, weights_list, strict=True)
            )

    return out


def _add_json_edges(
    out: nx.Graph,
    raw_edges: list[dict[str, Any]],
    metadata: dict[str, Any],
    *,
    directed: bool,
    doc_directed: bool,
) -> None:
    """Validate and insert edges (and optional positive weights) from a JSON document."""
    expect_weight = metadata.get("weighted") is True or any(
        "weight" in edge and edge["weight"] is not None for edge in raw_edges
    )
    for idx, edge in enumerate(raw_edges):
        source = int(edge["source"])
        target = int(edge["target"])
        edge_attrs: dict[str, Any] = {}
        if expect_weight:
            raw_w = edge.get("weight")
            if raw_w is None or isinstance(raw_w, bool):
                msg = f"edge {idx} ({source}, {target}) is missing a numeric weight"
                raise ValueError(msg)
            w = float(raw_w)
            if not np.isfinite(w) or w <= 0.0:
                msg = f"edge {idx} ({source}, {target}) weight must be finite and > 0, got {w}"
                raise ValueError(msg)
            edge_attrs["weight"] = w
        out.add_edge(source, target, **edge_attrs)
        if directed and not doc_directed:
            out.add_edge(target, source, **edge_attrs)


def to_networkx(
    graph: Graph | GraphInput,
    *,
    directed: bool = False,
    drop_edge_attrs: bool = False,
) -> nx.Graph:
    """Convert a ``plekton.Graph`` or a ``plekton`` JSON graph into a NetworkX graph.

    An in-memory ``Graph`` converts directly from its NumPy arrays
    (``drop_edge_attrs=True`` is needed to leave arbitrary ``edge_attrs``
    behind). Passing ``directed=True`` returns a ``DiGraph`` (doubling
    undirected edges in both directions, or preserving directed arcs as-is);
    converting a directed graph with ``directed=False`` raises
    :class:`ValueError`. Edge ``weights`` become the ``"weight"`` attribute on
    each edge. A node's ``original_id``, written by :func:`networkx_to_json`,
    becomes a node attribute of the same name.
    """
    if isinstance(graph, Graph):
        return _graph_to_networkx(
            graph,
            directed=directed,
            drop_edge_attrs=drop_edge_attrs,
        )

    doc = coerce_graph_dict(graph)
    metadata = doc.get("metadata") or {}
    schema = metadata.get("schema")
    if schema is not None and schema not in {"plekton.graph/v1", "plekton.graph/v2"}:
        msg = f"unsupported schema {schema!r}; expected 'plekton.graph/v1' or 'plekton.graph/v2'"
        raise ValueError(msg)
    doc_directed = bool(metadata.get("directed", False))
    if doc_directed and not directed:
        msg = (
            "to_networkx expects directed=True for a directed graph JSON; "
            "converting it with directed=False would lose arc directions"
        )
        raise ValueError(msg)
    out: nx.Graph = nx.DiGraph() if directed else nx.Graph()
    out.graph.update(metadata)

    for node in doc.get("nodes", []):
        attrs: dict[str, Any] = {}
        community = node.get("community")
        if community is not None:
            attrs["community"] = int(community)
        features = node.get("features")
        if features is not None:
            attrs["features"] = list(features)
        original_id = node.get("original_id")
        if original_id is not None:
            attrs["original_id"] = original_id
        out.add_node(int(node["id"]), **attrs)

    _add_json_edges(
        out,
        doc.get("edges", []),
        metadata,
        directed=directed,
        doc_directed=doc_directed,
    )
    return out


def _edge_homophily(
    canonical_edges: list[tuple[int, int]],
    communities: dict[int, int],
    n_unlabelled: int,
) -> tuple[float | None, str | None]:
    """Edge homophily, or ``None`` and the reason it is undefined.

    Same rule as :func:`plekton.metrics.homophily` — defined as soon as there are
    edges and labels, a single community included — with the labels read from the
    ``community`` attribute. A node without one has no label: when another node
    has one, the converter writes it in community ``0`` only because labels go on
    every node or on none, so measuring that stand-in would invent a value.
    ``n_unlabelled`` counts such nodes.
    """
    n_nodes = len(communities)
    if n_unlabelled > 0:
        if n_unlabelled == n_nodes:
            return None, "undefined here: no node carries a community attribute"
        return None, (
            f"undefined here: {n_unlabelled} of {n_nodes} nodes carry no community attribute"
        )
    if not canonical_edges:
        return None, HOMOPHILY_WITHOUT_EDGES
    n_matching = sum(1 for src, dst in canonical_edges if communities[src] == communities[dst])
    return n_matching / len(canonical_edges), None


def _original_id(node: object) -> int | str:
    """Return the JSON value that keeps ``node``'s NetworkX id: an ``int`` or a ``str``."""
    if isinstance(node, bool):
        msg = (
            f"networkx_to_json: node {node!r} is a bool, not an integer or string, so the "
            "JSON cannot keep its id as original_id"
        )
        raise TypeError(msg)
    if isinstance(node, str):
        return str(node)
    if isinstance(node, (int, np.integer)):
        return int(node)
    msg = (
        f"networkx_to_json: node {node!r} is neither an integer nor a string, so the "
        "JSON cannot keep its id as original_id"
    )
    raise TypeError(msg)


def _id_order(original_id: int | str) -> tuple[bool, int | str]:
    """Sort key: integer ids in ascending order, then string ids."""
    return isinstance(original_id, str), original_id


def _parse_community(attrs: dict[str, Any]) -> tuple[int, bool]:
    """Return ``(community, is_labelled)`` for one NetworkX node attribute dict."""
    if "community" not in attrs:
        # Unlabelled: written in community 0 only if another node carries a label.
        return 0, False
    raw = attrs["community"]
    if isinstance(raw, bool):
        msg = f"networkx_to_json: community must be an integer, got {raw!r}"
        raise TypeError(msg)
    try:
        community = operator.index(raw)
    except TypeError as exc:
        msg = f"networkx_to_json: community must be an integer, got {type(raw).__name__} ({raw!r})"
        raise TypeError(msg) from exc
    if community < 0:
        msg = f"networkx_to_json: community must be >= 0, got {community}"
        raise ValueError(msg)
    if community > _INT64_MAX:
        # plekton reads labels as int64: a larger one would make the file unreadable.
        msg = f"networkx_to_json: community must be <= {_INT64_MAX} (int64), got {community}"
        raise ValueError(msg)
    return community, True


def _carried_original_ids(
    graph: nx.Graph,
    ordered: list[tuple[int | str, Any]],
) -> list[int | str] | None:
    """Recover ``original_id`` node attributes when every node carries a unique valid one."""
    if not ordered or not all("original_id" in graph.nodes[node] for _, node in ordered):
        return None
    try:
        carried = [_original_id(graph.nodes[node]["original_id"]) for _, node in ordered]
    except TypeError:
        return None  # not an id: the attribute is the caller's own data, nothing carried
    if len(set(carried)) != len(carried):
        return None
    return carried


def _check_no_self_loops(graph: nx.Graph) -> None:
    """Refuse self-loops when ``drop_self_loops=False``."""
    for u, v in graph.edges():
        if u == v:
            msg = (
                f"networkx_to_json: self-loop on node {u!r} is not supported in "
                "plekton.graph/v2; pass drop_self_loops=True to discard self-loops"
            )
            raise ValueError(msg)


def _require_networkx(graph: object) -> None:
    """Refuse anything but a NetworkX graph, pointing a plekton.Graph at its own writer."""
    if not isinstance(graph, nx.Graph):
        msg = f"networkx_to_json expects a NetworkX graph, got {type(graph).__name__}"
        if isinstance(graph, Graph):
            msg += "; a plekton.Graph is written by plekton.to_json(graph)"
        raise TypeError(msg)


def _check_no_parallel_edges(graph: nx.Graph) -> None:
    """Refuse parallel edges, which a simple graph could only merge silently."""
    if not graph.is_multigraph():
        return
    for u, neighbours in graph.adj.items():
        for v, keyed in neighbours.items():
            if u != v and len(keyed) > 1:
                msg = (
                    f"networkx_to_json: nodes {u!r} and {v!r} are joined by {len(keyed)} "
                    "parallel edges, and plekton.graph/v2 represents simple graphs; merge them "
                    "first, for instance with nx.Graph(graph)"
                )
                raise ValueError(msg)


def _order_nodes(graph: nx.Graph) -> tuple[list[tuple[int | str, Any]], bool]:
    """Order nodes canonically, by their carried ``original_id`` when every node has one."""
    ordered = sorted(
        ((_original_id(node), node) for node in graph.nodes()),
        key=lambda pair: _id_order(pair[0]),
    )
    carried = _carried_original_ids(graph, ordered)
    if carried is not None:
        ordered = sorted(
            ((orig, node) for orig, (_, node) in zip(carried, ordered, strict=True)),
            key=lambda pair: _id_order(pair[0]),
        )
    renumbered = any(original_id != index for index, (original_id, _) in enumerate(ordered))
    return ordered, renumbered


def networkx_to_json(graph: nx.Graph, *, drop_self_loops: bool = False) -> str:
    """Serialise a NetworkX graph into canonical ``plekton.graph/v2`` JSON.

    Each node keeps an id: its NetworkX id, or, when every node carries a unique
    ``original_id`` attribute that is an integer or a string (as
    :func:`to_networkx` sets it, so a subgraph of a converted graph keeps its
    first ids), that attribute. Ids that are already exactly ``0 .. n-1`` stay,
    and no node carries ``original_id``. Otherwise every node is renumbered,
    integer ids in ascending order and then string ids (so the numbering does not
    depend on the order nodes were added in), and every node keeps its id in
    ``original_id``: the field is on all nodes or on none, and without it ``id``
    is the kept id. :func:`to_networkx` brings ``original_id`` back as a node
    attribute, and ``nx.relabel_nodes`` with that attribute restores the ids. A
    node id that is neither an integer nor a string raises :class:`TypeError`,
    and so does anything but a NetworkX graph (a :class:`plekton.Graph` is
    written by :func:`plekton.to_json`).

    Self-loops ``(u, u)`` are refused with :class:`ValueError` because
    ``plekton.graph/v2`` represents simple graphs; pass
    ``drop_self_loops=True`` to discard them explicitly. Parallel edges of a
    multigraph are refused too: merge them first, for instance with
    ``nx.Graph(graph)``. A ``community`` above the int64 range raises
    :class:`ValueError`, since plekton could not read the file back. The document is
    undirected and unweighted (``directed`` and ``weighted`` are ``false``): an
    arc of a directed graph becomes an edge, and edge attributes are not written.

    ``n_components`` counts connected components (weakly connected ones for a
    directed graph). ``homophily`` is the fraction of edges whose endpoints share a
    ``community``, a single community included (``1.0``). It is ``None`` (JSON
    ``null``), with a ``metrics_skipped`` entry giving the reason, when the graph
    has no edges or when a node carries no ``community`` attribute. When no node
    carries one, no node is written with a ``community``; when only some do, the
    others are written in community ``0``, because labels go on every node or on
    none, but they have no label.
    ``avg_degree_actual`` is omitted, with its reason, for a graph without nodes.
    """
    _require_networkx(graph)
    if not drop_self_loops:
        _check_no_self_loops(graph)
    _check_no_parallel_edges(graph)

    ordered, renumbered = _order_nodes(graph)
    position = {node: index for index, (_, node) in enumerate(ordered)}
    n_nodes = len(ordered)

    labels = [_parse_community(graph.nodes[node]) for _, node in ordered]
    n_unlabelled = sum(not labelled for _, labelled in labels)
    communities = {index: community for index, (community, _) in enumerate(labels)}
    nodes = []
    for index, (original_id, node) in enumerate(ordered):
        record: dict[str, object] = {"id": index}
        if renumbered:
            record["original_id"] = original_id
        if n_unlabelled < n_nodes:
            record["community"] = communities[index]
        features = graph.nodes[node].get("features")
        if features is not None:
            record["features"] = [float(v) for v in features]
        nodes.append(record)

    canonical_edges = sorted(
        {
            (min(position[u], position[v]), max(position[u], position[v]))
            for u, v in graph.edges()
            if u != v
        },
    )
    n_edges = len(canonical_edges)

    homophily, homophily_skipped = _edge_homophily(canonical_edges, communities, n_unlabelled)
    n_components = (
        nx.number_weakly_connected_components(graph)
        if graph.is_directed()
        else nx.number_connected_components(graph)
    )

    metadata: dict[str, Any] = {
        "schema": "plekton.graph/v2",
        "plekton_version": _PKG_VERSION,
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "directed": False,
        "weighted": False,
        "homophily": homophily,
    }
    skipped: list[dict[str, str]] = []
    if homophily_skipped is not None:
        skipped.append({"metric": "homophily", "reason": homophily_skipped})
    if n_nodes > 0:
        metadata["avg_degree_actual"] = 2.0 * n_edges / n_nodes
    else:
        skipped.append({"metric": "avg_degree_actual", "reason": _NO_NODE_TO_AVERAGE})
    metadata["n_components"] = int(n_components)
    if skipped:
        metadata["metrics_skipped"] = skipped
    schema = graph.graph.get("feature_schema")
    if schema is not None:
        metadata["feature_schema"] = schema

    graph_dict = {
        "metadata": metadata,
        "nodes": nodes,
        "edges": [{"source": src, "target": dst} for src, dst in canonical_edges],
    }
    return json.dumps(graph_dict, allow_nan=False)
