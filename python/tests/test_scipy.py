# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Tests for :mod:`plekton.scipy` — direct SciPy sparse matrix converters."""

from __future__ import annotations

import numpy as np
import plekton
import pytest

sp = pytest.importorskip("scipy.sparse")
from plekton.scipy import from_scipy_sparse, to_scipy_sparse


def test_undirected_csr_and_coo_round_trip() -> None:
    """Undirected graphs round-trip through symmetric CSR and COO matrices."""
    graph = plekton.generate_sbm(40, 2, 0.25, 0.03, seed=5)
    csr = to_scipy_sparse(graph, fmt="csr")
    coo = to_scipy_sparse(graph, fmt="coo")

    assert sp.isspmatrix_csr(csr)
    assert sp.isspmatrix_coo(coo)
    assert csr.shape == (40, 40)
    assert csr.nnz == 2 * graph.n_edges
    assert (csr - csr.T).nnz == 0

    rebuilt = from_scipy_sparse(csr)
    assert rebuilt.n_nodes == graph.n_nodes
    assert not rebuilt.directed
    np.testing.assert_array_equal(
        rebuilt.edges[np.lexsort((rebuilt.edges[:, 1], rebuilt.edges[:, 0]))],
        graph.edges[np.lexsort((graph.edges[:, 1], graph.edges[:, 0]))],
    )


def test_directed_and_edge_attr_round_trip() -> None:
    """Directed graphs and edge attributes round-trip without symmetrising."""
    weights = np.array([1.5, 2.5, 3.5], dtype=np.float64)
    graph = plekton.Graph(
        np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int64),
        n_nodes=4,
        directed=True,
        edge_attrs={"weight": weights},
    )
    mat = to_scipy_sparse(graph, fmt="csr", edge_attr="weight")
    assert mat.nnz == 3
    rebuilt = from_scipy_sparse(mat, directed=True, edge_attr="weight")
    assert rebuilt.directed
    assert rebuilt.n_nodes == 4
    np.testing.assert_array_equal(rebuilt.edges, graph.edges)
    np.testing.assert_array_equal(rebuilt.edge_attrs["weight"], weights)


def test_from_scipy_sparse_accepts_upper_triangular_and_rejects_bad_inputs() -> None:
    """Upper-triangular undirected matrices work; asymmetric, non-square, and loops fail."""
    upper = sp.coo_matrix(([2.0, 3.0], ([0, 1], [1, 2])), shape=(3, 3))
    g = from_scipy_sparse(upper, edge_attr="w")
    assert g.n_edges == 2
    np.testing.assert_array_equal(g.edge_attrs["w"], np.array([2.0, 3.0]))

    asym = sp.coo_matrix(([1.0, 1.0], ([0, 2], [1, 0])), shape=(3, 3))
    with pytest.raises(ValueError, match="symmetric"):
        from_scipy_sparse(asym)

    loop = sp.coo_matrix(([1.0], ([1], [1])), shape=(3, 3))
    with pytest.raises(ValueError, match="self-loops"):
        from_scipy_sparse(loop)

    rect = sp.csr_matrix((2, 3))
    with pytest.raises(ValueError, match="square"):
        from_scipy_sparse(rect)

    with pytest.raises(TypeError, match=r"scipy\.sparse"):
        from_scipy_sparse(np.eye(3))


def test_stored_zeros_are_not_edges() -> None:
    """B16: explicit zeros, and duplicates that cancel, became edges."""
    m = sp.csr_matrix((np.array([0.0, 1.0]), (np.array([0, 1]), np.array([1, 2]))), shape=(3, 3))
    assert from_scipy_sparse(m, directed=True).edges.tolist() == [[1, 2]]
    assert from_scipy_sparse(m, directed=True, edge_attr="w").edge_attrs["w"].tolist() == [1.0]
    weights = from_scipy_sparse(m, directed=True, weighted=True).weights
    assert weights is not None
    assert weights.tolist() == [1.0]
    c = sp.coo_matrix((np.array([1.0, -1.0]), (np.array([0, 0]), np.array([1, 1]))), shape=(2, 2))
    assert from_scipy_sparse(c, directed=True).n_edges == 0


def test_the_callers_coo_matrix_is_left_unchanged() -> None:
    """B17: duplicates of the caller's COO object were summed in place."""
    rows, cols = np.array([0, 0, 1, 2]), np.array([1, 1, 2, 3])
    for build in (sp.coo_matrix, sp.coo_array):
        coo = build((np.ones(4), (rows, cols)), shape=(4, 4))
        from_scipy_sparse(coo, directed=True)
        assert coo.nnz == 4
        np.testing.assert_array_equal(coo.data, np.ones(4))
