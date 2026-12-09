# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""SciPy sparse matrix converters for ``plekton``.

:func:`to_scipy_sparse` builds a ``scipy.sparse`` CSR or COO adjacency matrix
directly from a :class:`plekton.Graph`, and :func:`from_scipy_sparse` builds a
:class:`plekton.Graph` back from any square SciPy sparse matrix.

Requires::

    pip install plekton[scipy]
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from plekton._graph import Graph

__all__ = ["from_scipy_sparse", "to_scipy_sparse"]

_TWO_DIM = 2


def to_scipy_sparse(
    graph: Graph,
    *,
    fmt: Literal["csr", "coo"] = "csr",
    edge_attr: str | None = None,
    dtype: npt.DTypeLike | None = None,
) -> sp.csr_matrix | sp.coo_matrix:
    """Convert a :class:`plekton.Graph` directly into a SciPy sparse adjacency matrix.

    Undirected graphs produce a symmetric ``(n_nodes, n_nodes)`` matrix with
    both ``(u, v)`` and ``(v, u)`` populated; directed graphs populate ``(u, v)``
    only. When ``edge_attr`` is ``None``, entries come from ``graph.weights``
    when present and default to ones otherwise; pass ``edge_attr`` to fill
    entries from ``graph.edge_attrs[edge_attr]``.
    """
    if not isinstance(graph, Graph):
        msg = f"to_scipy_sparse expects a plekton.Graph, got {type(graph).__name__}"
        raise TypeError(msg)
    if fmt not in {"csr", "coo"}:
        msg = f"fmt must be 'csr' or 'coo', got {fmt!r}"
        raise ValueError(msg)

    edges = graph.edges
    n = graph.n_nodes
    if edge_attr is None:
        val_dtype = np.float64 if dtype is None else np.dtype(dtype)
        if graph.weights is not None:
            data = np.asarray(graph.weights, dtype=val_dtype)
        else:
            data = np.ones(edges.shape[0], dtype=val_dtype)
    else:
        if edge_attr not in graph.edge_attrs:
            available = ", ".join(sorted(graph.edge_attrs)) or "none"
            msg = f"edge_attr {edge_attr!r} not found (available: {available})"
            raise KeyError(msg)
        raw = graph.edge_attrs[edge_attr]
        data = np.asarray(raw, dtype=dtype) if dtype is not None else np.asarray(raw)

    if graph.directed:
        rows = edges[:, 0]
        cols = edges[:, 1]
        vals = data
    else:
        rows = np.concatenate((edges[:, 0], edges[:, 1]))
        cols = np.concatenate((edges[:, 1], edges[:, 0]))
        vals = np.concatenate((data, data))

    coo = sp.coo_matrix((vals, (rows, cols)), shape=(n, n))
    return coo.tocsr() if fmt == "csr" else coo


def _extract_undirected(
    row: np.ndarray,
    col: np.ndarray,
    data: np.ndarray,
    *,
    keep_weights: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Validate symmetry or upper-triangularity and return canonical ``u < v`` edges."""
    if np.any(row == col):
        msg = "undirected sparse matrix contains diagonal self-loops"
        raise ValueError(msg)

    upper = row < col
    lower = row > col
    u_rows, u_cols, u_data = row[upper], col[upper], data[upper]

    if np.any(lower):
        l_rows, l_cols, l_data = col[lower], row[lower], data[lower]
        u_order = np.lexsort((u_cols, u_rows))
        l_order = np.lexsort((l_cols, l_rows))
        if (
            u_rows.size != l_rows.size
            or not np.array_equal(u_rows[u_order], l_rows[l_order])
            or not np.array_equal(u_cols[u_order], l_cols[l_order])
        ):
            msg = (
                "undirected sparse matrix must be symmetric or upper-triangular; "
                "pass directed=True for asymmetric graphs"
            )
            raise ValueError(msg)
        if keep_weights and not np.array_equal(u_data[u_order], l_data[l_order]):
            msg = (
                "undirected sparse matrix has asymmetric edge weights; "
                "pass directed=True to preserve directional weights"
            )
            raise ValueError(msg)

    edges = np.column_stack((u_rows, u_cols)).astype(np.int64, copy=False)
    return edges, (u_data.copy() if keep_weights else None)


def from_scipy_sparse(
    matrix: sp.spmatrix | sp.sparray,
    *,
    directed: bool = False,
    edge_attr: str | None = None,
    weighted: bool = False,
) -> Graph:
    """Build a :class:`plekton.Graph` directly from a square SciPy sparse matrix.

    For undirected graphs, ``matrix`` must be symmetric or strictly
    upper-triangular with no diagonal self-loops; passing an asymmetric matrix
    raises :class:`ValueError`. Returned edges follow the sparse matrix's
    lexicographic ``(u, v)`` row order (the same edge set as a generator, though
    not necessarily the same row permutation). Pass ``weighted=True`` to store
    positive non-zero matrix values in ``graph.weights``, or ``edge_attr`` to
    store arbitrary non-zero values under ``graph.edge_attrs[edge_attr]``.
    Duplicate entries are summed, and an entry that is zero (stored explicitly,
    or duplicates that cancel) is no edge. ``matrix`` itself is left unchanged.
    """
    if not isinstance(directed, bool):
        msg = f"directed must be a bool, got {type(directed).__name__}"
        raise TypeError(msg)
    if not isinstance(weighted, bool):
        msg = f"weighted must be a bool, got {type(weighted).__name__}"
        raise TypeError(msg)
    if weighted and edge_attr is not None:
        msg = "pass either weighted=True or edge_attr=..., not both"
        raise ValueError(msg)
    if not sp.issparse(matrix):
        msg = f"from_scipy_sparse expects a scipy.sparse matrix/array, got {type(matrix).__name__}"
        raise TypeError(msg)

    shape = matrix.shape
    if len(shape) != _TWO_DIM or shape[0] != shape[1]:
        msg = f"adjacency matrix must be square 2-D, got shape {shape}"
        raise ValueError(msg)
    n_nodes = int(shape[0])

    keep_values = weighted or edge_attr is not None
    coo = matrix.tocoo(copy=True)  # tocoo() alone hands back a COO input, edited in place below
    coo.sum_duplicates()
    coo.eliminate_zeros()
    if directed:
        edges = np.column_stack((coo.row, coo.col)).astype(np.int64, copy=False)
        values = coo.data.copy() if keep_values else None
    else:
        edges, values = _extract_undirected(
            coo.row,
            coo.col,
            coo.data,
            keep_weights=keep_values,
        )

    weights = values if weighted else None
    edge_attrs = None if edge_attr is None or values is None else {edge_attr: values}
    return Graph(
        edges,
        n_nodes=n_nodes,
        weights=weights,
        directed=directed,
        edge_attrs=edge_attrs,
    )
