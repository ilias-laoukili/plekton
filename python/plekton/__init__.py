# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Python face of ``plekton`` — compiled Rust engine with zero-copy NumPy arrays.

The base package is deliberately lean: ``import plekton`` pulls only ``numpy``
(never ``torch`` or ``torch_geometric``). Everything revolves around one type,
:class:`plekton.Graph`: ``n_nodes`` nodes and an ``(E, 2)`` int64 edge array,
plus optional labels, features, per-edge attributes and metadata. It exposes:

- ``Graph``, with ``Graph.from_edge_index`` (PyG) and ``Graph.from_json``.
- Synthetic graph generators, each returning a ``Graph``: ``generate_sbm``,
  ``generate_sbm_from_fit``, ``generate_csbm``, ``generate_ba``, ``mixing_graph``.
- Canonical JSON: ``to_json(graph)``, and the JSON-to-JSON contract entry points
  ``generate_from_config`` and ``generate_mixing_graph_json``.
- Blockmodel estimation & community detection: ``plekton.fit``.
- Structural graph metrics: ``plekton.metrics``.
- Edge scoring (similarities, approximate effective resistance) and score-based or
  metric-backbone sparsification: ``plekton.sparsify``.
- Leakage-free group & temporal ML splitters: ``plekton.splits``.

Every randomised function takes ``seed=None`` by default, which draws a seed; the
generators record the seed that ran in ``graph.metadata["seed"]``.

Optional extras::

    from plekton.pyg import to_pyg              # pip install plekton[pyg]
    from plekton.hetero import to_hetero_data   # pip install plekton[pyg]
    from plekton.nx import to_networkx          # pip install plekton[networkx]
    from plekton.scipy import to_scipy_sparse   # pip install plekton[scipy]
    from plekton.presets import get_preset, list_presets
    from plekton.sweep import sweep
    from plekton.distributions import fit_from_dataset, generate_realistic

"""

from __future__ import annotations

import json
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Literal

import numpy as np

from plekton import fit, metrics, null, sparsify, splits, temporal
from plekton._generators import generate_ba, generate_csbm, generate_sbm, generate_sbm_from_fit
from plekton._graph import Graph, require_undirected_plain, thaw_metadata
from plekton._npz import write_npz
from plekton._plekton import generate_from_config as _generate_from_config
from plekton._plekton import (
    graph_to_json as _graph_to_json,
)
from plekton._seed import resolve_seed
from plekton.mixing import generate_mixing_graph_json, mixing_graph

if TYPE_CHECKING:
    from pathlib import Path


def generate_from_config(config_json: str) -> str:
    """Generate a graph from a JSON configuration string and return canonical JSON.

    When the configuration omits ``seed`` (or sets it to ``null``), a seed is
    drawn in Python and recorded in the output ``metadata["seed"]`` (``v2``),
    matching the convention of every other Python generator.
    """
    try:
        parsed = json.loads(config_json)
    except json.JSONDecodeError:
        return str(_generate_from_config(config_json))
    if isinstance(parsed, dict) and parsed.get("seed") is None:
        parsed = {**parsed, "seed": resolve_seed(None)}
        config_json = json.dumps(parsed)
    return str(_generate_from_config(config_json))


def to_json(
    graph: Graph,
    *,
    path: str | Path | None = None,
    drop_edge_attrs: bool = False,
    schema: Literal["v2", "v1", "plekton.graph/v2", "plekton.graph/v1"] = "v2",
) -> str:
    """Serialise a :class:`Graph` into canonical ``plekton.graph/v2`` (default) or ``v1`` JSON.

    ``v2`` preserves ``directed`` arcs, positive ``weights``, optional node
    ``labels`` (omitting ``community`` on unlabelled graphs), and stamps
    ``metadata.plekton_version`` for provenance. ``v1`` is kept for backward
    compatibility with undirected, unweighted readers.
    """
    if not isinstance(graph, Graph):
        msg = (
            f"to_json takes a plekton.Graph, got {type(graph).__name__}; build one with "
            "plekton.Graph(edges, n_nodes=...) or plekton.Graph.from_edge_index(...)"
        )
        raise TypeError(msg)
    if schema in {"v1", "plekton.graph/v1"}:
        require_undirected_plain(
            graph,
            target="plekton.graph/v1",
            verb="written",
            drop_edge_attrs=drop_edge_attrs,
        )
        if graph.weights is not None:
            msg = (
                "plekton.graph/v1 does not support edge weights; pass schema='v2' "
                "(the default) to serialise weighted graphs"
            )
            raise ValueError(msg)
    elif schema in {"v2", "plekton.graph/v2"}:
        if graph.edge_attrs and not drop_edge_attrs:
            names = ", ".join(sorted(graph.edge_attrs))
            msg = (
                f"plekton.graph/v2 does not carry arbitrary edge_attrs ({names}); pass "
                "drop_edge_attrs=True to write without them (or use plekton.save_npz)"
            )
            raise ValueError(msg)
    else:
        msg = f"unsupported schema {schema!r}; expected 'v2' or 'v1'"
        raise ValueError(msg)

    x = None if graph.x is None else np.ascontiguousarray(graph.x, dtype=np.float32)
    out_path = None if path is None else str(path)
    raw_seed = graph.metadata.get("seed")
    seed = (
        int(raw_seed)
        if isinstance(raw_seed, int)
        and not isinstance(raw_seed, bool)
        and 0 <= raw_seed < 2**64
        else None
    )
    # `edges.T` is a (2, E) view: the extension reads it without a copy.
    return str(
        _graph_to_json(
            graph.edges.T,
            graph.n_nodes,
            graph.labels,
            x,
            out_path,
            graph.weights,
            graph.directed,
            schema,
            seed,
        ),
    )


def save_npz(
    graph: Graph,
    path: str | Path,
    *,
    compressed: bool = True,
) -> Path:
    """Save a :class:`Graph` to a deterministic ``.npz`` archive (``plekton.graph/v2``).

    Preserves ``edges``, ``n_nodes``, ``directed``, optional ``labels``, ``x``,
    ``weights``, all ``edge_attrs`` and JSON-serialisable ``metadata``, stamped
    with ``plekton_schema`` and ``plekton_version``.
    """
    if not isinstance(graph, Graph):
        msg = f"save_npz expects a plekton.Graph, got {type(graph).__name__}"
        raise TypeError(msg)
    arrays: dict[str, np.ndarray] = {
        "n_nodes": np.asarray(graph.n_nodes, dtype=np.int64),
        "directed": np.asarray(graph.directed, dtype=np.bool_),
        "edges": graph.edges,
    }
    if graph.labels is not None:
        arrays["labels"] = graph.labels
    if graph.x is not None:
        arrays["x"] = graph.x
    if graph.weights is not None:
        arrays["weights"] = graph.weights
    for name, values in graph.edge_attrs.items():
        arrays[f"edge_attr__{name}"] = values
    meta = thaw_metadata(graph.metadata)
    if meta:
        arrays["metadata_json"] = np.asarray(
            json.dumps(meta, sort_keys=True, allow_nan=False),
            dtype=str,
        )
    return write_npz(
        path,
        arrays,
        schema="plekton.graph/v2",
        version=__version__,
        compressed=compressed,
    )


try:
    __version__: str = version("plekton")
except PackageNotFoundError:  # pragma: no cover - editable source tree without dist-info
    __version__ = "0.0.0+unknown"

__all__ = [
    "Graph",
    "__version__",
    "fit",
    "generate_ba",
    "generate_csbm",
    "generate_from_config",
    "generate_mixing_graph_json",
    "generate_sbm",
    "generate_sbm_from_fit",
    "metrics",
    "mixing_graph",
    "null",
    "save_npz",
    "sparsify",
    "splits",
    "temporal",
    "to_json",
]
