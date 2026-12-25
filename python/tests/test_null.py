# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Tests for ``plekton.null`` — degree-preserving null models and Rayon Monte Carlo tests."""

from __future__ import annotations

import numpy as np
import plekton
import pytest
from plekton import null


def _degrees(graph: plekton.Graph) -> np.ndarray:
    return np.bincount(graph.edges.ravel(), minlength=graph.n_nodes)


def test_is_graphical_and_configuration_model_simple() -> None:
    """Erdős-Gallai filters non-graphical inputs and configuration_model hits exact degrees."""
    assert null.is_graphical([]) is True
    assert null.is_graphical([2, 2, 2]) is True
    assert null.is_graphical([3, 3, 1, 1]) is False
    assert null.is_graphical([1, 1, 1]) is False

    degs = np.array([4, 3, 3, 2, 2, 2, 1, 1, 0], dtype=np.int64)
    g1 = null.configuration_model_simple(degs, seed=42)
    g2 = null.configuration_model_simple(degs, seed=42)
    assert g1.n_nodes == len(degs)
    np.testing.assert_array_equal(_degrees(g1), degs)
    np.testing.assert_array_equal(g1.edges, g2.edges)
    assert g1.metadata["seed"] == 42

    with pytest.raises(ValueError, match="not graphical"):
        null.configuration_model_simple([3, 3, 1, 1], seed=1)
    with pytest.raises(TypeError, match="integer"):
        null.configuration_model_simple([1.5, 1.5])
    with pytest.raises(TypeError, match="integer"):
        null.configuration_model_simple([True, True])
    with pytest.raises(ValueError, match="non-negative"):
        null.configuration_model_simple([-1, 1])


def test_configuration_model_simple_refuses_too_many_edges_up_front() -> None:
    """20000 nodes of degree 19999 ask for 2e8 edges, above MAX_CONFIGURATION_EDGES (B9)."""
    with pytest.raises(ValueError, match="MAX_CONFIGURATION_EDGES"):
        null.configuration_model_simple([19999] * 20000, n_swaps=0, seed=1)


def test_rewire_degree_preserving_keeps_exact_degrees_labels_and_x() -> None:
    """Maslov-Sneppen rewiring preserves exact node degrees, labels, features, and seed."""
    g = plekton.generate_csbm(60, 2, 0.85, 6.0, 4, 1.0, seed=7)
    r1 = null.rewire_degree_preserving(g, seed=101)
    r2 = null.rewire_degree_preserving(g, seed=101)
    np.testing.assert_array_equal(r1.edges, r2.edges)
    np.testing.assert_array_equal(_degrees(r1), _degrees(g))
    assert r1.labels is not None
    assert g.labels is not None
    np.testing.assert_array_equal(r1.labels, g.labels)
    assert r1.x is not None
    assert g.x is not None
    np.testing.assert_array_equal(r1.x, g.x)
    assert not np.array_equal(r1.edges, g.edges)

    directed = plekton.Graph([[0, 1], [1, 2]], n_nodes=3, directed=True)
    with pytest.raises(ValueError, match="undirected"):
        null.rewire_degree_preserving(directed, seed=1)


def test_null_distribution_builtin_and_custom_callable_agree() -> None:
    """Built-in Rust Rayon path and Python callable path produce identical distributions."""
    g = plekton.generate_sbm(80, 2, 0.3, 0.01, seed=13)
    res_rust = null.null_distribution(g, "adjusted_homophily", n_samples=40, seed=99)
    res_py = null.null_distribution(
        g,
        plekton.metrics.adjusted_homophily,
        n_samples=40,
        seed=99,
    )
    assert res_rust["n_valid"] == 40
    assert res_rust["observed"] == pytest.approx(res_py["observed"])
    np.testing.assert_allclose(res_rust["samples"], res_py["samples"], rtol=1e-12, atol=1e-12)
    assert res_rust["z_score"] == pytest.approx(res_py["z_score"], rel=1e-12)
    assert res_rust["p_greater"] == pytest.approx(res_py["p_greater"], rel=1e-12)
    assert res_rust["z_score"] is not None
    assert res_rust["z_score"] > 4.0

    # Zero-std rigid graph (K_3) gives z_score=None, never NaN or fabricated 0.0.
    tri = plekton.Graph([[0, 1], [0, 2], [1, 2]], n_nodes=3)
    rigid = null.null_distribution(tri, "clustering", n_samples=10, seed=1)
    assert rigid["observed"] == pytest.approx(1.0)
    assert rigid["std"] == pytest.approx(0.0)
    assert rigid["z_score"] is None

    # Rigid paw graph (transitivity = 0.6 constant): std must be exact 0.0 and z_score None.
    paw = plekton.Graph([[0, 1], [0, 2], [0, 3], [1, 2]], n_nodes=4)
    paw_res = null.null_distribution(paw, "transitivity", n_samples=50, seed=42)
    assert paw_res["std"] == 0.0
    assert paw_res["z_score"] is None
    assert null.is_graphical(np.array([2**63, 2**63], dtype=np.uint64)) is False
    assert null.is_graphical([2**63 + 1, 2**63 + 1]) is False

    # Weighted graph with custom callable drops weights on BOTH observed and replicas with warning.
    wg = plekton.Graph(
        [[0, 1], [1, 2], [2, 3], [0, 3]],
        n_nodes=4,
        weights=[10.0, 10.0, 10.0, 10.0],
        x=np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32),
    )
    with pytest.warns(RuntimeWarning, match="unweighted"):
        w_res = null.null_distribution(
            wg,
            plekton.metrics.dirichlet_energy,
            n_samples=5,
            n_swaps=0,
            seed=1,
        )
    assert w_res["observed"] == pytest.approx(float(w_res["samples"][0]))
    assert w_res["z_score"] is None

    with pytest.raises(ValueError, match="n_samples"):
        null.null_distribution(tri, "clustering", n_samples=0, seed=1)
    with pytest.raises(TypeError, match="n_samples must be an integer, got NoneType"):
        null.null_distribution(tri, "clustering", n_samples=None, seed=1)
    with pytest.raises(ValueError, match="unknown metric"):
        null.null_distribution(tri, "not_a_metric", n_samples=5, seed=1)
