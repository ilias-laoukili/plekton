# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Tests for Lot 6 large-graph realism generators: BTER, Hyperbolic S^1/H^2, AGM/BIGCLAM."""

from __future__ import annotations

import numpy as np
import plekton
import pytest
from plekton import fit, metrics


def test_bter_fit_and_generate_reproduce_clustering_and_are_deterministic() -> None:
    """fit_bter + generate_bter_from_fit reproduce strong clustering deterministically."""
    # Clustered source graph: disjoint cliques linked by sparse bridges.
    edges = []
    n_blocks = 20
    block_size = 8
    for b in range(n_blocks):
        base = b * block_size
        edges.extend(
            (base + i, base + j) for i in range(block_size) for j in range(i + 1, block_size)
        )
        if b + 1 < n_blocks:
            edges.append((base, (b + 1) * block_size))
    source = plekton.Graph(edges, n_nodes=n_blocks * block_size)

    fitted = fit.fit_bter(source)
    assert fitted["n_nodes"] == source.n_nodes
    assert fitted["n_edges"] == source.n_edges
    assert sum(cnt for _, cnt in fitted["degree_counts"]) == source.n_nodes

    g1 = plekton.generate_bter_from_fit(fitted, seed=42)
    g2 = plekton.generate_bter_from_fit(fitted, seed=42)
    np.testing.assert_array_equal(g1.edges, g2.edges)
    assert g1.n_nodes == source.n_nodes
    assert g1.metadata["model"] == "bter"
    assert g1.metadata["seed"] == 42

    cc = metrics.clustering(g1)
    assert cc is not None
    assert cc > 0.45

    # Dict inputs work too, and invalid inputs are refused.
    g_dict = plekton.generate_bter({0: 2, 1: 4, 4: 20}, {4: 0.7}, seed=7)
    assert g_dict.n_nodes == 26
    with pytest.raises(ValueError, match="degree >= 2"):
        plekton.generate_bter({2: 5}, {1: 0.5}, seed=1)
    with pytest.raises(TypeError, match="integer"):
        plekton.generate_bter({True: 5}, seed=1)


@pytest.mark.parametrize(("temperature", "floor"), [(0.3, 0.85), (0.9, 0.95)])
def test_bter_from_fit_keeps_hub_degrees(temperature: float, floor: float) -> None:
    """Dropped duplicate edges used to cost hubs up to 60 % of their degree."""
    source = plekton.generate_hyperbolic(1500, 10.0, temperature=temperature, seed=3)
    fitted = fit.fit_bter(source)
    hubs = np.sort(np.bincount(source.edges.ravel()))[-15:].mean()
    for seed in range(5):
        graph = plekton.generate_bter_from_fit(fitted, seed=seed)
        ratio = np.sort(np.bincount(graph.edges.ravel()))[-15:].mean() / hubs
        assert floor < ratio < 1.1
        assert graph.n_edges == pytest.approx(source.n_edges, rel=0.05)


def test_bter_refuses_degrees_no_simple_graph_can_have() -> None:
    """Twenty hubs of degree 500 among leaves pushed their missing edges onto the leaves."""
    with pytest.raises(ValueError, match="no simple graph has these degrees"):
        plekton.generate_bter({1: 980, 500: 20}, seed=1)


def test_hyperbolic_large_graphs_reach_their_mean_degree() -> None:
    """Above 4096 nodes a sampled calibration gave 9.4 to 10.5 for a requested 10."""
    for seed in range(8):
        graph = plekton.generate_hyperbolic(20_000, 10.0, seed=seed)
        assert 2 * graph.n_edges / 20_000 == pytest.approx(10.0, rel=0.015)


def test_hyperbolic_clustering_temperature_coords_and_validation() -> None:
    """Hyperbolic S^1/H^2 preserves mean degree, drops clustering with T, and exports coords."""
    cold = plekton.generate_hyperbolic(
        300,
        8.0,
        gamma=2.5,
        temperature=0.2,
        include_coords=True,
        seed=11,
    )
    cold2 = plekton.generate_hyperbolic(
        300,
        8.0,
        gamma=2.5,
        temperature=0.2,
        include_coords=True,
        seed=11,
    )
    np.testing.assert_array_equal(cold.edges, cold2.edges)
    assert cold.x is not None
    assert cold2.x is not None
    assert cold.x.shape == (300, 2)
    assert cold.x.dtype == np.float32
    np.testing.assert_array_equal(cold.x, cold2.x)
    assert cold.metadata["model"] == "hyperbolic"

    hot = plekton.generate_hyperbolic(300, 8.0, gamma=2.5, temperature=1.8, seed=11)
    assert hot.x is None
    cc_cold = metrics.clustering(cold)
    cc_hot = metrics.clustering(hot)
    assert cc_cold is not None
    assert cc_hot is not None
    assert cc_cold > 0.35
    assert cc_cold > 2.5 * cc_hot

    mean_deg_cold = 2.0 * cold.n_edges / cold.n_nodes
    assert 6.0 <= mean_deg_cold <= 10.5

    with pytest.raises(ValueError, match="gamma"):
        plekton.generate_hyperbolic(20, 4.0, gamma=2.0, seed=1)
    with pytest.raises(ValueError, match="temperature"):
        plekton.generate_hyperbolic(20, 4.0, temperature=0.0, seed=1)
    with pytest.raises(TypeError, match="bool"):
        plekton.generate_hyperbolic(20, 4.0, include_coords="yes", seed=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("temperature", [50.0, 100.0])
def test_hyperbolic_mean_degree_holds_at_high_temperature(temperature: float) -> None:
    """B2: mu is calibrated below e^-200, where the search used to stop and overshoot."""
    graph = plekton.generate_hyperbolic(1000, 4.0, temperature=temperature, seed=1)
    assert 2.0 * graph.n_edges / graph.n_nodes == pytest.approx(4.0, abs=0.4)


def test_hyperbolic_refuses_a_temperature_no_mu_can_calibrate() -> None:
    """B2: when no representable mu reaches avg_degree, a ValueError says so."""
    with pytest.raises(ValueError, match="no mu gives mean degree"):
        plekton.generate_hyperbolic(100, 4.0, temperature=1e300, seed=1)


@pytest.mark.parametrize("n_nodes", [1000, 3000])
def test_hyperbolic_mean_degree_is_calibrated_seed_after_seed(n_nodes: int) -> None:
    """B3: from 512 nodes, 256 strided pivots missed avg_degree by up to 30%."""
    degrees = [
        2.0 * plekton.generate_hyperbolic(n_nodes, 4.0, seed=seed).n_edges / n_nodes
        for seed in range(8)
    ]
    assert max(abs(degree - 4.0) for degree in degrees) < 0.25, degrees


def test_agm_and_overlapping_sbm_and_slpa_roundtrip() -> None:
    """AGM/BIGCLAM accepts dense matrices and SLPA memberships, preserving determinism."""
    aff = np.array(
        [
            [1.2, 0.0],
            [1.2, 0.8],
            [0.0, 1.0],
            [0.0, 0.0],
        ],
        dtype=np.float64,
    )
    g1 = plekton.generate_agm(aff, background_prob=0.05, seed=9)
    g2 = plekton.generate_agm(aff, background_prob=0.05, seed=9)
    np.testing.assert_array_equal(g1.edges, g2.edges)
    # Node 3 has zero affiliations => labels must stay None (never fabricated).
    assert g1.labels is None

    # All nodes affiliated => dominant labels present.
    aff_full = np.array([[1.0, 0.2], [0.2, 1.5], [0.9, 0.1]], dtype=np.float64)
    g_full = plekton.generate_agm(aff_full, seed=3)
    assert g_full.labels is not None
    np.testing.assert_array_equal(g_full.labels, np.array([0, 1, 0], dtype=np.int64))

    # Synthetic overlapping SBM + SLPA -> generate_agm_from_communities bridge.
    ov = plekton.generate_overlapping_sbm(
        80,
        4,
        avg_memberships=2.0,
        affiliation_strength=0.6,
        background_prob=0.01,
        seed=17,
    )
    assert ov.n_nodes == 80
    assert ov.n_edges > 0
    assert ov.labels is not None
    detected = fit.overlapping_communities(ov, seed=17, rounds=40, threshold=0.2)
    regen = plekton.generate_agm_from_communities(
        detected,
        n_nodes=ov.n_nodes,
        affiliation_strength=0.5,
        background_prob=0.005,
        seed=17,
    )
    assert regen.n_nodes == 80
    assert regen.n_edges > 0

    with pytest.raises(ValueError, match="non-negative"):
        plekton.generate_agm(np.array([[-0.1, 0.5]]), seed=1)
    with pytest.raises(ValueError, match="avg_memberships"):
        plekton.generate_overlapping_sbm(20, 3, avg_memberships=3.5, seed=1)
