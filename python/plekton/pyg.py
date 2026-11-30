# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""PyTorch Geometric converter for ``plekton``.

:func:`to_pyg` turns a :class:`plekton.Graph`, or any canonical
``plekton.graph/v1`` JSON document, into a ``torch_geometric.data.Data``.

Requires::

    pip install plekton[pyg]

Quick start
-----------
>>> import plekton
>>> from plekton.pyg import to_pyg
>>> graph = plekton.generate_sbm(500, 5, 0.3, 0.02, seed=0)
>>> data = to_pyg(graph)
"""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data

from plekton._graph import Graph
from plekton._graph_io import GraphInput, coerce_graph_json


def to_pyg(graph: Graph | GraphInput, *, drop_edge_attrs: bool = False) -> Data:
    """Convert a ``plekton.Graph`` or a ``plekton`` JSON graph into a PyG ``Data``.

    An in-memory ``Graph`` converts directly from its NumPy arrays without a JSON
    round-trip (it must be undirected, and ``drop_edge_attrs=True`` is needed to
    leave its edge attributes behind); a JSON string, parsed dict or ``.json``
    path is read with :meth:`plekton.Graph.from_json`. ``edge_index`` lists every
    edge in both directions, ``y`` holds the communities, ``x`` the features if any.
    """
    if isinstance(graph, Graph):
        if graph.directed:
            msg = (
                "to_pyg expects an undirected plekton.Graph: a directed Graph cannot be "
                "converted without losing the direction of its arcs"
            )
            raise ValueError(msg)
        if graph.edge_attrs and not drop_edge_attrs:
            names = ", ".join(sorted(graph.edge_attrs))
            msg = (
                f"to_pyg does not carry edge attributes ({names}); pass "
                "drop_edge_attrs=True to convert without them"
            )
            raise ValueError(msg)
        parsed = graph
    else:
        parsed = Graph.from_json(coerce_graph_json(graph))

    labels = (
        np.zeros(parsed.n_nodes, dtype=np.int64)
        if parsed.labels is None
        else parsed.labels.copy()
    )
    data = Data(
        edge_index=torch.from_numpy(parsed.edge_index),
        y=torch.from_numpy(labels),
        num_nodes=parsed.n_nodes,
    )
    if parsed.x is not None:
        x_arr = np.ascontiguousarray(parsed.x, dtype=np.float32)
        data.x = torch.from_numpy(x_arr)
    schema = parsed.metadata.get("feature_schema")
    if schema is not None:
        data.feature_schema = schema
    return data
