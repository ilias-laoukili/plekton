# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""PyTorch Geometric converter for ``plekton``.

:func:`to_pyg` turns a :class:`plekton.Graph`, or any canonical
``plekton.graph/v1`` or ``v2`` JSON document, into a ``torch_geometric.data.Data``.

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

from typing import TYPE_CHECKING

import numpy as np
import torch
from torch_geometric.data import Data

from plekton._graph import Graph

if TYPE_CHECKING:
    from plekton._graph_io import GraphInput


def to_pyg(graph: Graph | GraphInput, *, drop_edge_attrs: bool = False) -> Data:
    """Convert a ``plekton.Graph`` or a ``plekton`` JSON graph into a PyG ``Data``.

    An in-memory ``Graph`` converts directly from its NumPy arrays without a JSON
    round-trip (``drop_edge_attrs=True`` is needed to leave arbitrary
    ``edge_attrs`` behind); a JSON string, parsed dict or ``.json`` path is read
    with :meth:`plekton.Graph.from_json`. Undirected graphs list every edge in
    both directions in ``edge_index`` (and duplicate ``edge_weight`` to match);
    directed graphs store one column per arc. ``y`` is attached when labels are
    present, ``x`` when features are present (cast to float32, PyG's convention),
    and ``edge_weight`` when ``weights`` are present.
    """
    if isinstance(graph, Graph):
        if graph.edge_attrs and not drop_edge_attrs:
            names = ", ".join(sorted(graph.edge_attrs))
            msg = (
                f"to_pyg does not carry edge attributes ({names}); pass "
                "drop_edge_attrs=True to convert without them"
            )
            raise ValueError(msg)
        parsed = graph
    else:
        parsed = Graph.from_json(graph)

    ei = parsed.edge_index
    if not ei.flags.writeable:
        # 1-edge directed graphs yield a C-contiguous read-only view of Graph.edges;
        # copy so PyTorch never warns or aliases immutable Graph storage.
        ei = ei.copy()
    data = Data(
        edge_index=torch.from_numpy(ei),
        num_nodes=parsed.n_nodes,
    )
    if parsed.labels is not None:
        data.y = torch.from_numpy(parsed.labels.copy())
    if parsed.weights is not None:
        w = (
            parsed.weights.copy()
            if parsed.directed
            else np.concatenate((parsed.weights, parsed.weights))
        )
        data.edge_weight = torch.from_numpy(w)
    if parsed.x is not None:
        # Copy when read-only so torch.from_numpy never warns or aliases immutable Graph.x.
        x_arr = np.ascontiguousarray(parsed.x, dtype=np.float32)
        if not x_arr.flags.writeable:
            x_arr = x_arr.copy()
        data.x = torch.from_numpy(x_arr)
    schema = parsed.metadata.get("feature_schema")
    if schema is not None:
        data.feature_schema = schema
    return data
