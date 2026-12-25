# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Smoke tests for :mod:`plekton.sparsify`.

The Rust core carries the algorithm tests; these cover the seam the Rust suite cannot see —
the Python wrapper, its Graph handling, and the invariants a caller depends on.

No torch here: sparsify is pure Rust plus NumPy and must stay importable in the torch-free
environment.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import plekton
import pytest
from plekton import metrics, sparsify

# The pendant node the isolates guard must keep attached.
_PENDANT_NODE = 3

# A 40-node path: what the isolates guard leaves of it shows that it is no connectivity
# guarantee.
_PATH_NODES = 40
_PATH_PAIRS = _PATH_NODES // 2

# A triangle plus a pendant: enough structure for every metric to say something different,
# small enough to reason about by hand.
EDGES = np.array([[0, 1], [0, 2], [1, 2], [0, 3]], dtype=np.int64)
N_NODES = 4
GRAPH = plekton.Graph(EDGES, n_nodes=N_NODES)


def _clique(n: int) -> plekton.Graph:
    return plekton.Graph([(u, v) for u in range(n) for v in range(u + 1, n)], n_nodes=n)


def _linked(first: plekton.Graph, second: plekton.Graph, weight: float) -> plekton.Graph:
    """Join two graphs of unit weights by one edge of the given weight."""
    n = first.n_nodes
    edges = np.vstack([first.edges, second.edges + n, [[n - 1, n]]])
    weights = np.append(np.ones(len(edges) - 1), weight)
    return plekton.Graph(edges, n_nodes=n + second.n_nodes, weights=weights)


def test_similarity_scores_returns_one_float_per_edge() -> None:
    """Similarity scores returns one float per edge."""
    scores = sparsify.similarity_scores(GRAPH, "jaccard")

    assert isinstance(scores, np.ndarray)
    assert scores.shape == (GRAPH.n_edges,)
    assert scores.dtype == np.float64


@pytest.mark.parametrize("metric", ["jaccard", "adamic_adar", "degree_product"])
def test_every_structural_metric_scores_the_whole_edge_list(metric: str) -> None:
    """Every structural metric scores the whole edge list."""
    scores = sparsify.similarity_scores(GRAPH, metric)
    assert scores.shape == (GRAPH.n_edges,)
    assert np.all(np.isfinite(scores)), f"{metric} produced a non-finite score"


def test_the_pendant_edge_scores_lowest_under_jaccard() -> None:
    """The pendant edge scores lowest under jaccard."""
    # (0,3) is the only edge whose endpoints share no neighbour, so it must rank last —
    # this is the property a sparsifier is actually relied on for.
    scores = sparsify.similarity_scores(GRAPH, "jaccard")
    assert scores[3] == pytest.approx(0.0)
    assert scores[:3].min() > scores[3]


def test_feature_cosine_uses_the_graph_features() -> None:
    """feature_cosine reads graph.x by default and refuses a graph without features."""
    x = np.array([[1.0, 0.0], [1.0, 0.1], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    with_x = plekton.Graph(EDGES, n_nodes=N_NODES, x=x)
    np.testing.assert_array_equal(
        sparsify.similarity_scores(with_x, "feature_cosine"),
        sparsify.similarity_scores(GRAPH, "feature_cosine", features=x),
    )
    with pytest.raises(ValueError, match="features"):
        sparsify.similarity_scores(GRAPH, "feature_cosine")


def test_select_mask_is_boolean_and_edge_aligned() -> None:
    """Select mask is boolean, edge aligned, and applies through edge_subgraph."""
    scores = sparsify.similarity_scores(GRAPH, "jaccard")
    keep = sparsify.select_mask(GRAPH, scores, "threshold", retention_ratio=0.5)

    assert keep.dtype == np.bool_
    assert keep.shape == (GRAPH.n_edges,)
    sparse = GRAPH.edge_subgraph(keep)
    assert sparse.n_nodes == GRAPH.n_nodes
    assert sparse.n_edges == int(keep.sum())


def test_select_mask_keeps_29_edges_out_of_100_for_a_ratio_of_029() -> None:
    """The floating-point product is just below 29, and its floor gave 28."""
    path = plekton.Graph([(i, i + 1) for i in range(100)], n_nodes=101)
    keep = sparsify.select_mask(path, np.ones(100), "threshold", 0.29, guard="none")
    assert keep.sum() == 29


def test_the_isolates_guard_leaves_no_node_stranded() -> None:
    """The isolates guard, on by default, leaves no node stranded."""
    scores = sparsify.similarity_scores(GRAPH, "jaccard")
    for keep in (
        sparsify.select_mask(GRAPH, scores, "threshold", retention_ratio=0.25, guard="isolates"),
        sparsify.select_mask(GRAPH, scores, "threshold", retention_ratio=0.25),
    ):
        # Node 3 hangs off the lowest-scoring edge, so an unguarded threshold would isolate it.
        survivors = set(GRAPH.edges[keep].flatten().tolist())
        assert _PENDANT_NODE in survivors, "the isolates guard must keep the pendant attached"


def test_without_the_guard_the_pendant_node_is_isolated() -> None:
    """With ``guard="none"`` the selection is kept as the threshold made it."""
    scores = sparsify.similarity_scores(GRAPH, "jaccard")
    keep = sparsify.select_mask(GRAPH, scores, "threshold", retention_ratio=0.25, guard="none")
    assert _PENDANT_NODE not in set(GRAPH.edges[keep].flatten().tolist())


def test_the_isolates_guard_does_not_keep_a_path_connected() -> None:
    """No node is isolated, yet the path falls apart: the guard does not keep connectivity."""
    path = plekton.Graph([(i, i + 1) for i in range(_PATH_NODES - 1)], n_nodes=_PATH_NODES)
    # High scores on (0, 1), (2, 3), …, (38, 39): the threshold keeps 19 of these 20 edges
    # and the guard gives the 20th back, so every other edge of the path survives.
    scores = np.array([1.0 if i % 2 == 0 else 0.0 for i in range(path.n_edges)])
    keep = sparsify.select_mask(path, scores, "threshold", retention_ratio=0.5, guard="isolates")
    sparse = path.edge_subgraph(keep)

    degrees = np.bincount(sparse.edges.ravel(), minlength=_PATH_NODES)
    assert (degrees > 0).all(), "a node was left isolated"
    assert plekton.metrics.components(sparse) == _PATH_PAIRS
    # The restored edge comes on top of the threshold's budget: 20 edges kept, not 19.
    unguarded = sparsify.select_mask(path, scores, "threshold", retention_ratio=0.5, guard="none")
    assert int(unguarded.sum()) == _PATH_PAIRS - 1
    assert int(keep.sum()) == _PATH_PAIRS


def test_an_unknown_guard_is_refused() -> None:
    """A guard that does not exist is refused, not ignored."""
    scores = sparsify.similarity_scores(GRAPH, "jaccard")
    with pytest.raises(
        ValueError,
        match=r"unknown guard 'bogus' \(expected none, isolates, forest\)",
    ):
        sparsify.select_mask(GRAPH, scores, "threshold", retention_ratio=0.5, guard="bogus")  # type: ignore[arg-type]


def test_forest_guard_preserves_connected_components_on_path() -> None:
    """``guard="forest"`` restores a spanning forest so the path stays connected."""
    path = plekton.Graph([(i, i + 1) for i in range(_PATH_NODES - 1)], n_nodes=_PATH_NODES)
    scores = np.array([1.0 if i % 2 == 0 else 0.0 for i in range(path.n_edges)])
    keep = sparsify.select_mask(path, scores, "threshold", retention_ratio=0.25, guard="forest")
    sparse = path.edge_subgraph(keep)
    assert plekton.metrics.components(sparse) == 1
    assert sparse.n_edges == _PATH_NODES - 1


def test_the_old_keyword_is_gone() -> None:
    """``preserve_connectivity`` named a guarantee the guard never gave; it no longer exists."""
    scores = sparsify.similarity_scores(GRAPH, "jaccard")
    with pytest.raises(TypeError, match="preserve_connectivity"):
        sparsify.select_mask(
            GRAPH,
            scores,
            "threshold",
            retention_ratio=0.5,
            preserve_connectivity=True,
        )


def test_approx_effective_resistance_is_finite_and_edge_aligned() -> None:
    """Approx effective resistance is finite and edge aligned."""
    resistance = sparsify.approx_effective_resistance(GRAPH, seed=42)
    assert resistance.shape == (GRAPH.n_edges,)
    assert np.all(np.isfinite(resistance))


def test_a_seeded_run_is_reproducible() -> None:
    """A seeded run is reproducible."""
    # The approximation is randomised; a fixed seed must still give a fixed answer, or no
    # result computed with it is comparable to another.
    first = sparsify.approx_effective_resistance(GRAPH, seed=7)
    second = sparsify.approx_effective_resistance(GRAPH, seed=7)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("epsilon", [0.0, -0.3, float("nan"), float("inf")])
def test_an_invalid_epsilon_is_refused(epsilon: float) -> None:
    """An invalid epsilon is refused."""
    # epsilon = 0 used to overflow the projection and abort the whole interpreter;
    # NaN and inf silently collapsed it to a single projection.
    with pytest.raises(ValueError, match="epsilon"):
        sparsify.approx_effective_resistance(GRAPH, epsilon=epsilon)


def test_a_vanishing_epsilon_is_refused_rather_than_overflowed() -> None:
    """A vanishing epsilon is refused rather than overflowed."""
    # k = 24 ln(n) / epsilon^2 saturates here, so the n x k projection cannot exist. A
    # merely small epsilon would request a real, huge allocation: never test that one.
    with pytest.raises(ValueError, match="projection"):
        sparsify.approx_effective_resistance(GRAPH, epsilon=1e-10)


def test_metric_backbone_mask_is_boolean_and_edge_aligned() -> None:
    """Metric backbone mask is boolean and edge aligned."""
    scores = sparsify.similarity_scores(GRAPH, "jaccard")
    keep = sparsify.metric_backbone_mask(GRAPH, scores, distances_are_similarity=True)
    assert keep.dtype == np.bool_
    assert keep.shape == (GRAPH.n_edges,)


@pytest.mark.parametrize("unit", [1e-300, 1e-10, 1.0, 1e10])
def test_the_metric_backbone_does_not_depend_on_the_unit(unit: float) -> None:
    """The tolerance is relative: an absolute 1e-9 kept every edge at distances near 1e-10."""
    triangle = plekton.Graph([[0, 1], [0, 2], [1, 2]], n_nodes=3)
    keep = sparsify.metric_backbone_mask(triangle, np.array([1.0, 3.0, 1.0]) * unit)
    assert keep.tolist() == [True, False, True]


@pytest.mark.parametrize("transform", ["linear", "inverse"])
def test_similarities_equal_up_to_rounding_stay_in_the_backbone(
    transform: Literal["linear", "inverse"],
) -> None:
    """Parallel feature vectors all have cosine 1; the last digit must not decide."""
    features = np.outer(np.arange(1, 41), [1, 2, 3, 5, 7])
    g = plekton.Graph(_clique(40).edges, n_nodes=40, x=features)
    keep = sparsify.metric_backbone_mask(
        g,
        sparsify.similarity_scores(g, "feature_cosine"),
        distances_are_similarity=True,
        similarity_transform=transform,
    )
    assert keep.all()


def test_a_loose_tolerance_is_enough_with_equal_weights() -> None:
    """Without a weak link the solver stops at the tolerance it was given."""
    g = plekton.generate_sbm(400, 2, 0.2, 0.05, seed=1)
    iterations = [
        sparsify.approx_effective_resistance(
            g,
            weights=np.ones(g.n_edges),
            max_dim=8,
            cg_tol=tol,
            seed=1,
            return_diagnostics=True,
        )[1]["max_iters_reached"]
        for tol in (1e-2, 1e-4)
    ]
    assert iterations[0] < iterations[1]


def test_list_input_is_coerced_like_an_array() -> None:
    """List input is coerced like an array."""
    # An edge array-like with n_nodes= must give the same answer as the Graph it describes.
    from_list = sparsify.similarity_scores(
        [[0, 1], [0, 2], [1, 2], [0, 3]],
        "jaccard",
        n_nodes=N_NODES,
    )
    from_graph = sparsify.similarity_scores(GRAPH, "jaccard")
    np.testing.assert_array_equal(from_list, from_graph)


def test_an_out_of_range_endpoint_is_refused() -> None:
    """An out of range endpoint is refused."""
    # Silently accepting it would index past the node set and score a node that is not there.
    bad = np.array([[0, 99]], dtype=np.int64)
    with pytest.raises(IndexError, match="out of range"):
        sparsify.similarity_scores(bad, "jaccard", n_nodes=N_NODES)


def test_an_unknown_metric_is_refused_rather_than_defaulted() -> None:
    """An unknown metric is refused rather than defaulted."""
    with pytest.raises(ValueError, match="unknown metric"):
        sparsify.similarity_scores(GRAPH, "not_a_metric")


def test_an_empty_edge_list_is_handled() -> None:
    """An empty edge list is handled."""
    empty = plekton.Graph(np.empty((0, 2), dtype=np.int64), n_nodes=0)
    scores = sparsify.similarity_scores(empty, "jaccard")
    assert scores.shape == (0,)


def test_a_directed_graph_is_refused() -> None:
    """Sparsification has undirected semantics: a directed graph is refused, not reinterpreted."""
    arcs = plekton.Graph([[0, 1], [1, 0]], n_nodes=2, directed=True)
    with pytest.raises(ValueError, match="undirected"):
        sparsify.similarity_scores(arcs, "jaccard")


def test_degree_aware_sampled_keep_lowest_max_dim_and_nan_backbone() -> None:
    """Cover degree_aware, sampled determinism, keep_lowest, max_dim, and NaN backbone guard."""
    scores = sparsify.similarity_scores(GRAPH, "jaccard")

    deg_mask = sparsify.select_mask(GRAPH, scores, "degree_aware", retention_ratio=0.5)
    assert deg_mask.dtype == np.bool_
    assert deg_mask.shape == (GRAPH.n_edges,)

    s1 = sparsify.select_mask(GRAPH, scores, "sampled", retention_ratio=0.5, seed=7)
    s2 = sparsify.select_mask(GRAPH, scores, "sampled", retention_ratio=0.5, seed=7)
    np.testing.assert_array_equal(s1, s2)

    low_mask = sparsify.select_mask(
        GRAPH,
        scores,
        "threshold",
        retention_ratio=0.25,
        keep_lowest=True,
        guard="none",
    )
    assert bool(low_mask[_PENDANT_NODE])

    er = sparsify.approx_effective_resistance(GRAPH, max_dim=8, seed=7)
    assert er.shape == (GRAPH.n_edges,)
    assert np.all(np.isfinite(er))

    bad_scores = np.array([1.0, float("nan"), 0.5, 0.2], dtype=np.float64)
    with pytest.raises(ValueError, match="finite"):
        sparsify.metric_backbone_mask(GRAPH, bad_scores, distances_are_similarity=True)

    pos_scores = np.array([1.0, 0.5, 0.5, 0.25], dtype=np.float64)
    inv_mask = sparsify.metric_backbone_mask(
        GRAPH,
        pos_scores,
        distances_are_similarity=True,
        similarity_transform="inverse",
    )
    assert inv_mask.dtype == np.bool_
    assert inv_mask.shape == (GRAPH.n_edges,)

    zero_inv_mask = sparsify.metric_backbone_mask(
        GRAPH,
        np.array([1.0, 0.5, 0.5, 0.0], dtype=np.float64),
        distances_are_similarity=True,
        similarity_transform="inverse",
    )
    assert zero_inv_mask.dtype == np.bool_
    assert not bool(zero_inv_mask[3])

    with pytest.raises(ValueError, match="edge distance"):
        sparsify.metric_backbone_mask(
            GRAPH,
            np.array([1.0, 0.5, 0.5, -0.1], dtype=np.float64),
            distances_are_similarity=True,
            similarity_transform="inverse",
        )
    with pytest.raises(ValueError, match="similarity_transform"):
        sparsify.metric_backbone_mask(
            GRAPH,
            pos_scores,
            distances_are_similarity=True,
            similarity_transform="bogus",  # type: ignore[arg-type]
        )

    bad_feats = np.array(
        [[float("nan"), 1.0], [0.0, 1.0], [1.0, 0.0], [0.5, 0.5]],
        dtype=np.float32,
    )
    with pytest.raises(ValueError, match="finite"):
        sparsify.similarity_scores(GRAPH, "feature_cosine", features=bad_feats)


def test_weighted_approx_er_diagnostics_and_warning() -> None:
    """Weighted ER uses graph.weights, reports diagnostics, and warns on non-convergence."""
    path_edges = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
    weights = np.array([0.5, 2.0, 4.0], dtype=np.float64)
    g = plekton.Graph(path_edges, n_nodes=4, weights=weights)
    scores, diag = sparsify.approx_effective_resistance(
        g,
        epsilon=0.08,
        max_dim=512,
        seed=123,
        return_diagnostics=True,
    )
    assert diag["converged"] is True
    assert diag["unconverged_cols"] == 0
    assert diag["total_effective_resistance"] is not None
    expected = 1.0 / weights
    np.testing.assert_allclose(scores, expected, rtol=0.15)

    # Disconnected graph has total_effective_resistance=None, never 0.0.
    disc = plekton.Graph([[0, 1], [2, 3]], n_nodes=4)
    _, disc_diag = sparsify.approx_effective_resistance(
        disc,
        max_dim=16,
        seed=1,
        return_diagnostics=True,
    )
    assert disc_diag["total_effective_resistance"] is None

    # Tiny CG budget triggers RuntimeWarning when return_diagnostics=False.
    long_path = plekton.Graph([(i, i + 1) for i in range(49)], n_nodes=50)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        sparsify.approx_effective_resistance(
            long_path,
            max_dim=8,
            max_cg_iters=2,
            cg_tol=1e-12,
            seed=5,
        )

    with pytest.raises(ValueError, match="cg_tol"):
        sparsify.approx_effective_resistance(g, cg_tol=0.0, seed=1)
    with pytest.raises(ValueError, match="max_cg_iters"):
        sparsify.approx_effective_resistance(g, max_cg_iters=0, seed=1)
    with pytest.raises(ValueError, match="max_dim"):
        sparsify.approx_effective_resistance(g, max_dim=0, seed=1)


def test_a_weak_link_between_two_sbms_has_its_resistance() -> None:
    """An edge of weight 1e-5 between two SBMs of 1500 nodes has resistance 100,000, not 0.028."""
    first, second = (plekton.generate_sbm(1500, 2, 0.1, 0.01, seed=seed) for seed in (1, 2))
    g = _linked(first, second, 1e-5)
    assert g.weights is not None
    scores, diag = sparsify.approx_effective_resistance(
        g,
        max_dim=256,
        seed=1,
        return_diagnostics=True,
    )
    assert diag["converged"] is True
    # Four standard deviations of the projection noise, sqrt(2 / 256).
    assert scores[np.argmin(g.weights)] == pytest.approx(1e5, rel=0.35)


@pytest.mark.parametrize("seed", range(5))
def test_spectral_sparsify_keeps_a_weak_link_between_two_cliques(seed: int) -> None:
    """Two K_100 joined by an edge of weight 1e-8 stay connected; they came apart every time."""
    g = _linked(_clique(100), _clique(100), 1e-8)
    sparse = sparsify.spectral_sparsify(g, 0.3, max_dim=64, seed=seed)
    assert metrics.components(sparse) == 1


def test_weights_beyond_double_precision_are_reported() -> None:
    """A link of weight 1e-14 cannot be resolved: all three functions warn, naming the weights."""
    g = _linked(_clique(30), _clique(30), 1e-14)
    match = "narrow the range of the weights"
    with pytest.warns(RuntimeWarning, match=match):
        sparsify.approx_effective_resistance(g, max_dim=64, seed=1)
    with pytest.warns(RuntimeWarning, match=match):
        sparsify.spectral_sparsify(g, 0.3, max_dim=64, seed=1)
    with pytest.warns(RuntimeWarning, match=match):
        metrics.total_effective_resistance(g, max_dim=64, seed=1)


@pytest.mark.parametrize("mode", ["independent", "with_replacement"])
def test_weights_that_overflow_once_reweighted_are_refused(
    mode: Literal["independent", "with_replacement"],
) -> None:
    """The error names the reweighting, and no infinite weight is returned."""
    g = _clique(12)
    weights = np.full(g.n_edges, 1e308)
    for function in (sparsify.spectral_sparsify, sparsify.spectral_sparsify_weights):
        with pytest.raises(ValueError, match="small enough to be reweighted, got 1e308"):
            function(g, 0.3, weights=weights, mode=mode, seed=1)


def test_spectral_sparsify_returns_weighted_graph_and_matches_weights_helper() -> None:
    """Spectral sparsification returns a weighted Graph preserving labels/x and unbiased weights."""
    g = plekton.generate_sbm(60, 2, 0.35, 0.05, seed=11)
    sparse = sparsify.spectral_sparsify(
        g,
        0.5,
        mode="independent",
        epsilon=0.25,
        max_dim=64,
        seed=11,
    )
    mask, kept_w = sparsify.spectral_sparsify_weights(
        g,
        0.5,
        mode="independent",
        epsilon=0.25,
        max_dim=64,
        seed=11,
    )
    assert isinstance(sparse, plekton.Graph)
    assert sparse.n_nodes == g.n_nodes
    assert sparse.labels is not None
    assert sparse.weights is not None
    np.testing.assert_array_equal(sparse.edges, g.edges[mask])
    np.testing.assert_array_equal(sparse.weights, kept_w)
    assert np.all(sparse.weights > 0.0)

    # With-replacement mode and error paths.
    sparse_wr = sparsify.spectral_sparsify(
        g,
        0.5,
        mode="with_replacement",
        n_samples=80,
        max_dim=32,
        seed=11,
    )
    assert sparse_wr.weights is not None
    assert sparse_wr.n_edges <= 80
    with pytest.raises(ValueError, match="n_samples"):
        sparsify.spectral_sparsify(g, 0.5, mode="independent", n_samples=10, seed=1)
    # B7: no bound on n_samples (10**12 draws ran for hours), and -1 was an OverflowError.
    with pytest.raises(ValueError, match="n_samples must be <= 100000000"):
        sparsify.spectral_sparsify(g, 0.5, mode="with_replacement", n_samples=10**12, seed=1)
    with pytest.raises(ValueError, match="n_samples must be >= 1, got -1"):
        sparsify.spectral_sparsify(g, 0.5, mode="with_replacement", n_samples=-1, seed=1)


def test_spectral_sparsify_records_the_seed_it_drew() -> None:
    """With seed=None the drawn seed is in the metadata, and replays the same graph."""
    g = plekton.generate_sbm(60, 2, 0.3, 0.05, seed=4)
    first = sparsify.spectral_sparsify(g, 0.5, max_dim=32)
    seed = first.metadata["seed"]
    assert isinstance(seed, int)
    again = sparsify.spectral_sparsify(g, 0.5, max_dim=32, seed=seed)
    np.testing.assert_array_equal(again.edges, first.edges)
    assert again.metadata["seed"] == seed


def test_disparity_filter_mask_analytic_and_corrections() -> None:
    """Disparity filter matches Serrano et al. analytic p-values and corrections."""
    edges = np.array([[0, 1], [0, 2], [0, 3], [0, 4]], dtype=np.int64)
    weights = np.array([97.0, 1.0, 1.0, 1.0], dtype=np.float64)
    g = plekton.Graph(edges, n_nodes=5, weights=weights)

    mask, pvals, adj = sparsify.disparity_filter_mask(
        g,
        alpha=0.05,
        correction="bh",
        return_pvalues=True,
    )
    assert mask.tolist() == [True, False, False, False]
    assert pvals[0] == pytest.approx(0.03**3, rel=1e-12)
    assert adj[0] == pytest.approx(4.0 * (0.03**3), rel=1e-12)

    mask_bonf = sparsify.disparity_filter_mask(g, alpha=0.05, correction="bonferroni")
    assert mask_bonf.tolist() == [True, False, False, False]

    unweighted = plekton.Graph(edges, n_nodes=5)
    with pytest.raises(ValueError, match="weights"):
        sparsify.disparity_filter_mask(unweighted, alpha=0.05)
