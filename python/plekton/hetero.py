# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""``plekton.hetero-graph/v1`` → a PyTorch Geometric :class:`HeteroData`.

The Python half of the bridge ``plekton_entity::hetero`` writes. Node types are
entity kinds, edge types are PyG's canonical ``(source type, relation,
destination type)`` triples, and the indices are already local to their own node
type — so this is a transcription, not a conversion.

**No node features are invented, and that is the whole reason this module is
small.** The artifact states its feature stance explicitly; a loader that found
no ``x`` and quietly used ones, or degrees, would be handing a model a
representation nobody chose and reporting the score as if somebody had. When the
artifact says ``none``, ``HeteroData`` gets ``num_nodes`` per type and no ``x``,
which is what PyG is designed to accept for a structure-only graph.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._graph import Graph
from ._graph_io import GraphInput, coerce_graph_dict

if TYPE_CHECKING:  # pragma: no cover - import-time only for type checkers
    from numpy.typing import NDArray
    from torch_geometric.data import HeteroData

SCHEMA = "plekton.hetero-graph/v1"

__all__ = ["SCHEMA", "FeaturesNotProvidedError", "to_hetero_data"]


class FeaturesNotProvidedError(RuntimeError):
    """Raised when a caller asks for features an artifact does not carry.

    Deliberately an error rather than a silent zero tensor. An entity graph's
    attributes are an open string map; turning one into a feature vector is a
    modelling decision, and making it here would put it somewhere nobody looks.
    """


def _require_hetero_sections(document: dict[str, object]) -> tuple[dict[str, object], list[object]]:
    """Validate that a hetero-graph document carries both ``nodes`` and ``edges``."""
    if "nodes" not in document:
        msg = f"{SCHEMA} document is missing required 'nodes' mapping"
        raise ValueError(msg)
    raw_nodes = document["nodes"]
    if not isinstance(raw_nodes, dict):
        msg = f"{SCHEMA} 'nodes' must be a mapping, got {type(raw_nodes).__name__}"
        raise TypeError(msg)
    if "edges" not in document:
        msg = f"{SCHEMA} document is missing required 'edges' list"
        raise ValueError(msg)
    raw_edges = document["edges"]
    if not isinstance(raw_edges, list):
        msg = f"{SCHEMA} 'edges' must be a list, got {type(raw_edges).__name__}"
        raise TypeError(msg)
    return raw_nodes, raw_edges


def _node_ids(raw_nodes: dict[str, object]) -> dict[str, list[object]]:
    """Check that every node type maps to a list of ids."""
    checked: dict[str, list[object]] = {}
    for node_type, ids in raw_nodes.items():
        if not isinstance(ids, list):
            msg = f"{SCHEMA} nodes[{node_type!r}] must be a list, got {type(ids).__name__}"
            raise TypeError(msg)
        checked[node_type] = ids
    return checked


_EDGE_KEYS = ("src_type", "relation", "dst_type", "edge_index")


def _edge_triple(edge: dict[str, object]) -> tuple[str, str, str]:
    """Extract and type-check the ``(src_type, relation, dst_type)`` string triple."""
    src_type = edge["src_type"]
    relation = edge["relation"]
    dst_type = edge["dst_type"]
    for field, val in (("src_type", src_type), ("relation", relation), ("dst_type", dst_type)):
        if not isinstance(val, str):
            msg = f"{SCHEMA} edge {field!r} must be a string, got {type(val).__name__}"
            raise TypeError(msg)
    assert isinstance(src_type, str)  # noqa: S101 - verified above
    assert isinstance(relation, str)  # noqa: S101 - verified above
    assert isinstance(dst_type, str)  # noqa: S101 - verified above
    return src_type, relation, dst_type


def _edge_block(
    edge: object,
    sizes: dict[str, int],
) -> tuple[tuple[str, str, str], NDArray[np.int64]]:
    """Validate one edge block: its keys, its node types, and indices local to them."""
    if not isinstance(edge, dict):
        msg = f"{SCHEMA} edge entry must be a mapping, got {type(edge).__name__}"
        raise TypeError(msg)
    missing = [name for name in _EDGE_KEYS if name not in edge]
    if missing:
        msg = f"{SCHEMA} edge entry is missing {', '.join(missing)}"
        raise ValueError(msg)
    key = _edge_triple(edge)
    try:
        index = np.asarray(edge["edge_index"])
    except ValueError as exc:  # rows of unequal length
        msg = f"edge_index for {key!r} must have shape (2, E); its rows differ in length"
        raise ValueError(msg) from exc
    if index.ndim != 2 or index.shape[0] != 2:  # noqa: PLR2004
        msg = f"edge_index for {key!r} must have shape (2, E), got {index.shape}"
        raise ValueError(msg)
    if index.size and index.dtype.kind not in "iu":
        msg = f"edge_index for {key!r} must hold integers, got {index.dtype}"
        raise ValueError(msg)
    for row, node_type in ((index[0], key[0]), (index[1], key[2])):
        if node_type not in sizes:
            msg = f"edge type {key!r} uses node type {node_type!r}, which 'nodes' does not declare"
            raise ValueError(msg)
        if row.size and (row.min() < 0 or row.max() >= sizes[node_type]):
            msg = (
                f"edge_index for {key!r} holds indices {row.min()} to {row.max()}, but "
                f"{node_type!r} has {sizes[node_type]} nodes (indices 0 to {sizes[node_type] - 1})"
            )
            raise ValueError(msg)
    return key, index.astype(np.int64, copy=False)


def to_hetero_data(graph: GraphInput, *, require_features: bool = False) -> HeteroData:
    """Build a :class:`HeteroData` from a heterogeneous graph artifact.

    Parameters
    ----------
    graph
        A path, a JSON string, or a parsed dict, as elsewhere in this package.
    require_features
        Raise :class:`FeaturesNotProvidedError` rather than returning a
        structure-only graph. Off by default: a structure-only graph is the
        honest product of an entity graph, and a caller who needs features
        should have to say so.

    Raises
    ------
    TypeError
        If ``graph`` is a :class:`plekton.Graph`: that type is homogeneous, with no
        node or relation types to map; ``to_pyg(graph).to_heterogeneous()`` is
        PyG's own conversion.
    ValueError
        If the document is not ``plekton.hetero-graph/v1``, or if an edge block
        lacks a key, names a node type ``nodes`` does not declare, or holds an
        index outside ``0 .. len(nodes[type]) - 1``. The document is checked
        before torch is imported.
    FeaturesNotProvidedError
        If ``require_features``: this reader returns no node features, since
        ``plekton.hetero-graph/v1`` has no field that carries them.

    """
    if isinstance(graph, Graph):
        msg = (
            "to_hetero_data reads plekton.hetero-graph/v1 documents (typed entity graphs); "
            "a plekton.Graph is homogeneous. Use plekton.pyg.to_pyg(graph).to_heterogeneous()"
        )
        raise TypeError(msg)
    document = coerce_graph_dict(graph)
    schema = document.get("schema")
    if schema != SCHEMA:
        msg = (
            f"this reads {SCHEMA!r}; that document says {schema!r}. "
            "`plekton_entity::hetero::to_hetero` writes this format."
        )
        raise ValueError(msg)

    raw_features = document.get("features")
    if raw_features is not None and not isinstance(raw_features, dict):
        msg = f"{SCHEMA} 'features' must be a mapping, got {type(raw_features).__name__}"
        raise TypeError(msg)
    features = raw_features or {}
    stance = features.get("stance")
    if require_features:
        why = features.get("why", "")
        msg = (
            f"the artifact carries no node features (stance={stance!r}). {why} "
            "Pass require_features=False to work with the structure alone."
        )
        if stance == "provided":
            msg = (
                f"the artifact says its node features are provided, but {SCHEMA} has no "
                "field that carries them, so this reader returns none. "
                "Pass require_features=False to work with the structure alone."
            )
        raise FeaturesNotProvidedError(msg)

    raw_nodes, raw_edges = _require_hetero_sections(document)
    node_ids = _node_ids(raw_nodes)
    sizes = {node_type: len(ids) for node_type, ids in node_ids.items()}
    blocks: dict[tuple[str, str, str], NDArray[np.int64]] = {}
    for edge in raw_edges:
        key, index = _edge_block(edge, sizes)
        if key in blocks:
            msg = f"duplicate edge type {key!r} in {SCHEMA}"
            raise ValueError(msg)
        blocks[key] = index

    import torch  # noqa: PLC0415 - torch is an optional extra, not a base-package dependency
    from torch_geometric.data import (  # noqa: PLC0415 - torch_geometric is an optional extra
        HeteroData,
    )

    data = HeteroData()
    for node_type, ids in node_ids.items():
        # `num_nodes` and no `x`: PyG's own representation of a structure-only
        # node type. Setting an `x` of ones here is the exact substitution this
        # module exists to refuse.
        data[node_type].num_nodes = len(ids)
        data[node_type].ids = list(ids)
    for key, index in blocks.items():
        data[key].edge_index = torch.as_tensor(index, dtype=torch.long)

    return data
