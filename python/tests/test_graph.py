# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Tests for :class:`plekton.Graph` — construction, validation, layouts, and seeds."""

from __future__ import annotations

import json
import pickle
from importlib.metadata import version
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

plekton = pytest.importorskip("plekton")
Graph = plekton.Graph
from plekton.hetero import to_hetero_data  # torch-free: torch is imported only on use

# A triangle plus a pendant edge, canonical (u < v).
EDGES = np.array([[0, 1], [0, 2], [1, 2], [2, 3]], dtype=np.int64)


# ── Construction ──────────────────────────────────────────────────────────────


def test_a_graph_holds_its_edges_and_nodes() -> None:
    """Edges come back as a read-only int64 (E, 2) array; n_nodes counts isolated nodes."""
    graph = Graph(EDGES, n_nodes=6)
    np.testing.assert_array_equal(graph.edges, EDGES)
    assert graph.edges.dtype == np.int64
    assert graph.edges.flags.c_contiguous
    assert graph.n_nodes == 6
    assert graph.n_edges == len(EDGES)
    assert graph.labels is None
    assert graph.x is None
    assert not graph.directed
    assert dict(graph.metadata) == {}
    assert dict(graph.edge_attrs) == {}


def test_a_list_of_pairs_is_accepted() -> None:
    """A plain list of pairs gives the same graph as the array."""
    np.testing.assert_array_equal(Graph(EDGES.tolist(), n_nodes=4).edges, EDGES)


@pytest.mark.parametrize(
    "empty",
    [[], np.empty((0, 2), dtype=np.int64), np.zeros((0, 2)), np.empty((2, 0), dtype=np.int64)],
)
def test_an_empty_edge_list_gives_an_edgeless_graph(empty: object) -> None:
    """Any empty edge input is an edgeless graph, isolated nodes included."""
    graph = Graph(empty, n_nodes=5)
    assert graph.n_edges == 0
    assert graph.edges.shape == (0, 2)
    assert graph.edge_index.shape == (2, 0)
    assert plekton.metrics.components(graph) == 5


def test_labels_features_metadata_and_edge_attrs_are_stored() -> None:
    """Optional parts are validated against the graph and stored read-only."""
    x = np.arange(8, dtype=np.float64).reshape(4, 2)
    graph = Graph(
        EDGES,
        n_nodes=4,
        labels=[0, 0, 1, 1],
        x=x,
        metadata={"source": "test", "report": {"within": 0.5}},
        edge_attrs={"weight": [0.1, 0.2, 0.3, 0.4]},
    )
    np.testing.assert_array_equal(graph.labels, [0, 0, 1, 1])
    assert graph.labels is not None
    assert graph.labels.dtype == np.int64
    assert graph.x is not None
    assert graph.x.dtype == np.float64  # the feature dtype is kept
    assert graph.metadata["report"]["within"] == pytest.approx(0.5)
    np.testing.assert_array_equal(graph.edge_attrs["weight"], [0.1, 0.2, 0.3, 0.4])


def test_repr_summarises_without_arrays() -> None:
    """The repr names the parts, not their contents."""
    graph = Graph(EDGES, n_nodes=4, labels=[0, 0, 1, 1], edge_attrs={"w": [1, 2, 3, 4]})
    assert repr(graph) == "Graph(n_nodes=4, n_edges=4, labels, edge_attrs=['w'])"


# ── Immutability ──────────────────────────────────────────────────────────────


def test_attributes_cannot_be_set_or_deleted() -> None:
    """A Graph never changes."""
    graph = Graph(EDGES, n_nodes=4)
    with pytest.raises(AttributeError, match="immutable"):
        graph.n_nodes = 10
    with pytest.raises(AttributeError, match="immutable"):
        del graph.edges


def test_every_exposed_array_is_read_only() -> None:
    """Edges, labels, features and edge attributes cannot be written through the Graph."""
    graph = Graph(
        EDGES,
        n_nodes=4,
        labels=[0, 0, 1, 1],
        x=np.ones((4, 2)),
        edge_attrs={"w": np.ones(4)},
    )
    arrays = [graph.edges, graph.labels, graph.x, graph.edge_attrs["w"]]
    for arr in arrays:
        assert arr is not None
        with pytest.raises(ValueError, match="read-only"):
            arr[0] = 0


def test_metadata_is_frozen_all_the_way_down() -> None:
    """Nested metadata mappings are read-only too."""
    graph = Graph(EDGES, n_nodes=4, metadata={"report": {"within": 0.5}, "seq": [1, 2]})
    with pytest.raises(TypeError):
        graph.metadata["report"]["within"] = 1.0
    with pytest.raises(TypeError):
        graph.edge_attrs["new"] = np.zeros(4)
    assert graph.metadata["seq"] == (1, 2)


def test_immutability_does_not_cover_the_callers_array() -> None:
    """Documented: without a copy, the caller's array still writes through."""
    caller = EDGES.copy()
    graph = Graph(caller, n_nodes=4)  # int64, C-contiguous: kept as a view, not copied
    assert np.shares_memory(graph.edges, caller)
    caller[3] = [1, 3]
    np.testing.assert_array_equal(graph.edges[3], [1, 3])


# ── Validation (undirected) ───────────────────────────────────────────────────


def test_a_two_by_e_array_is_refused_with_a_pointer() -> None:
    """A (2, E) array is an edge_index, not an edge list: refused, with the way out."""
    with pytest.raises(ValueError, match="from_edge_index"):
        Graph(EDGES.T, n_nodes=4)


def test_an_edge_in_both_directions_is_refused() -> None:
    """Passing edge_index.T would double every degree; it is refused instead."""
    with pytest.raises(ValueError, match="both directions"):
        Graph(np.vstack([EDGES, EDGES[:1, ::-1]]), n_nodes=4)


def test_a_repeated_edge_is_refused() -> None:
    """A simple graph lists each edge once."""
    with pytest.raises(ValueError, match="appears twice"):
        Graph(np.vstack([EDGES, EDGES[:1]]), n_nodes=4)


def test_a_self_loop_is_refused() -> None:
    """A simple graph has no self-loop."""
    with pytest.raises(ValueError, match="self-loop"):
        Graph([[0, 1], [2, 2]], n_nodes=3)


def test_a_reversed_edge_is_refused_not_reoriented() -> None:
    """(v, u) with v > u is refused with the fix, never silently swapped."""
    with pytest.raises(ValueError, match=r"np\.sort"):
        Graph([[0, 1], [3, 2]], n_nodes=4)


@pytest.mark.parametrize("bad", [[[0, 4]], [[-1, 2]]])
def test_an_id_out_of_range_is_refused(bad: list[list[int]]) -> None:
    """Every id must lie in [0, n_nodes)."""
    with pytest.raises(IndexError, match="out of range"):
        Graph(bad, n_nodes=4)


@pytest.mark.parametrize("bad", [np.array([[0.0, 1.0]]), np.array([[True, False]])])
def test_a_non_integer_dtype_is_refused(bad: np.ndarray) -> None:
    """Floats are refused, never truncated; booleans are not ids either."""
    with pytest.raises(TypeError, match="integer"):
        Graph(bad, n_nodes=4)


def test_a_wrong_shape_is_refused() -> None:
    """Anything that is not (E, 2) is refused."""
    with pytest.raises(ValueError, match=r"\(E, 2\)"):
        Graph([[0, 1, 2]], n_nodes=4)


@pytest.mark.parametrize("n_nodes", [-1, 2.0, True])
def test_n_nodes_must_be_a_non_negative_integer(n_nodes: object) -> None:
    """n_nodes is a count."""
    with pytest.raises((TypeError, ValueError)):
        Graph([], n_nodes=n_nodes)


_HUGE = 10**15  # above MAX_NODES: allocating per node used to abort the interpreter (B1)
_HUGE_GRAPH = Graph([[0, 1]], n_nodes=_HUGE)  # holds its edges only
_HUGE_REQUESTS: dict[str, Callable[[], object]] = {
    "generate_sbm": lambda: plekton.generate_sbm(_HUGE, 2, 0.0, 0.0),
    "generate_csbm": lambda: plekton.generate_csbm(_HUGE, 2, 0.5, 0.0, 2, 1.0),
    "generate_ba": lambda: plekton.generate_ba(_HUGE, m=1),
    "mixing_graph": lambda: plekton.mixing_graph(_HUGE, mean_degree=1.0),
    "generate_bter": lambda: plekton.generate_bter({0: _HUGE}),
    "generate_bter 2**61": lambda: plekton.generate_bter({0: 2**61}),
    "generate_hyperbolic": lambda: plekton.generate_hyperbolic(_HUGE, 1e-20),
    "generate_hyperbolic 2**61": lambda: plekton.generate_hyperbolic(2**61, 1e-30),
    "generate_agm_from_communities": lambda: plekton.generate_agm_from_communities(
        [[0, 1]],
        n_nodes=_HUGE,
    ),
    "generate_overlapping_sbm": lambda: plekton.generate_overlapping_sbm(
        _HUGE,
        2,
        avg_memberships=1.0,
        affiliation_strength=1e-30,
    ),
    # Every call that reads a graph goes through one check.
    "metrics": lambda: plekton.metrics.degree_summary(_HUGE_GRAPH),
    "fit": lambda: plekton.fit.label_propagation(_HUGE_GRAPH),
    "null": lambda: plekton.null.rewire_degree_preserving(_HUGE_GRAPH),
    "sparsify": lambda: plekton.sparsify.similarity_scores(_HUGE_GRAPH, "jaccard"),
}


@pytest.mark.parametrize("request_name", list(_HUGE_REQUESTS))
def test_a_huge_node_count_is_refused_before_allocating(request_name: str) -> None:
    """Above MAX_NODES every native call raises ValueError instead of aborting (B1)."""
    with pytest.raises(ValueError, match="MAX_NODES"):
        _HUGE_REQUESTS[request_name]()


def test_an_average_degree_is_reached_or_refused() -> None:
    """One community lost 30 % of its edges; an unreachable degree gave 10.9 for 20."""
    one = plekton.generate_csbm(2000, 1, 0.7, 10.0, 4, 1.0, seed=1)
    assert 2 * one.n_edges / 2000 == pytest.approx(10.0, abs=0.5)
    with pytest.raises(ValueError, match=r"avg_degree \(20\) cannot be reached"):
        plekton.generate_csbm(1000, 100, 0.9, 20.0, 4, 1.0)


def test_a_config_key_the_model_ignores_is_refused() -> None:
    """An sbm config accepted ensure_connected and returned hundreds of components."""
    parameters = {"n_nodes": 100, "n_communities": 2, "avg_degree": 1.0, "ensure_connected": True}
    with pytest.raises(ValueError, match="does not use ensure_connected"):
        plekton.generate_from_config(json.dumps({"model_type": "sbm", "parameters": parameters}))
    parameters["ensure_connected"] = False
    plekton.generate_from_config(json.dumps({"model_type": "sbm", "parameters": parameters}))


def test_huge_features_are_refused_before_allocating() -> None:
    """The class centroids, 80 GB here, used to be filled before the size check."""
    with pytest.raises(ValueError, match="MAX_FEATURE_FLOATS"):
        plekton.generate_csbm(2, 1, 0.5, 1.0, 10**10, 1.0)


@pytest.mark.parametrize("metadata", [[1], "abc", 5, []])
@pytest.mark.parametrize("build", [Graph, plekton.temporal.EventGraph], ids=["Graph", "EventGraph"])
def test_metadata_must_be_a_mapping(build: Callable[..., object], metadata: object) -> None:
    """Graph kept a tuple or a string, and EventGraph raised an empty AssertionError."""
    parts = {} if build is Graph else {"timestamps": [0.5]}
    with pytest.raises(TypeError, match="metadata must be a mapping, got"):
        build([[0, 1]], n_nodes=2, metadata=metadata, **parts)


def test_parts_must_match_the_graph() -> None:
    """Labels, features and edge attributes must line up with nodes and edges."""
    with pytest.raises(ValueError, match="labels"):
        Graph(EDGES, n_nodes=4, labels=[0, 1])
    with pytest.raises(ValueError, match="non-negative"):
        Graph(EDGES, n_nodes=4, labels=[0, -1, 0, 0])
    with pytest.raises(ValueError, match="x must have shape"):
        Graph(EDGES, n_nodes=4, x=np.ones((3, 2)))
    with pytest.raises(ValueError, match="one entry per edge"):
        Graph(EDGES, n_nodes=4, edge_attrs={"w": [1.0, 2.0]})


# ── Validation (directed) ─────────────────────────────────────────────────────


def test_directed_arcs_follow_their_own_rules() -> None:
    """(u, v) and (v, u) are two arcs; u < v does not apply; loops and repeats are refused."""
    arcs = Graph([[0, 1], [1, 0], [2, 1]], n_nodes=3, directed=True)
    assert arcs.n_edges == 3
    np.testing.assert_array_equal(arcs.edge_index, [[0, 1, 2], [1, 0, 1]])
    with pytest.raises(ValueError, match="appears twice"):
        Graph([[0, 1], [0, 1]], n_nodes=2, directed=True)
    with pytest.raises(ValueError, match="self-loop"):
        Graph([[1, 1]], n_nodes=2, directed=True)


# ── edge_index <-> edges ──────────────────────────────────────────────────────


def test_edge_index_lists_every_edge_then_its_reverse() -> None:
    """The PyG layout: E columns, then the same columns reversed (2E in all)."""
    graph = Graph(EDGES, n_nodes=4)
    expected = np.concatenate([EDGES.T, EDGES[:, ::-1].T], axis=1)
    np.testing.assert_array_equal(graph.edge_index, expected)
    assert graph.edge_index.flags.c_contiguous


def test_edge_index_is_rebuilt_on_every_access() -> None:
    """Not cached: each access is a fresh array the caller owns."""
    graph = Graph(EDGES, n_nodes=4)
    first = graph.edge_index
    first[0, 0] = 99
    assert graph.edge_index[0, 0] == EDGES[0, 0]


def test_from_edge_index_round_trips_exactly() -> None:
    """Graph.from_edge_index(g.edge_index) gives back g.edges, in order."""
    for graph in (
        Graph(EDGES, n_nodes=4),
        plekton.generate_sbm(300, 3, 0.1, 0.01, seed=2),
        plekton.generate_ba(100, m=3, seed=4),
    ):
        back = Graph.from_edge_index(graph.edge_index, n_nodes=graph.n_nodes)
        np.testing.assert_array_equal(back.edges, graph.edges)
    arcs = Graph([[0, 1], [1, 0], [2, 1]], n_nodes=3, directed=True)
    back = Graph.from_edge_index(arcs.edge_index, n_nodes=3, directed=True)
    np.testing.assert_array_equal(back.edges, arcs.edges)


def test_from_edge_index_accepts_any_column_order() -> None:
    """A PyG edge_index sorted by source still works; edges follow the u < v columns."""
    edge_index = np.array([[0, 1, 1, 2], [1, 0, 2, 1]])
    graph = Graph.from_edge_index(edge_index, n_nodes=3)
    np.testing.assert_array_equal(graph.edges, [[0, 1], [1, 2]])


@pytest.mark.parametrize(
    ("edge_index", "match"),
    [
        (np.array([[0, 1], [1, 2]]), "both directions"),  # one direction only
        (np.array([[0, 0, 1], [1, 1, 0]]), "more than once"),  # repeated column
        (np.array([[0, 1, 2], [1, 0, 2]]), "self-loop"),
        (np.array([[0, 1, 2], [1, 0, 3]]), "out of range"),
    ],
)
def test_from_edge_index_needs_each_edge_once_each_way(edge_index: np.ndarray, match: str) -> None:
    """Undirected: every edge exactly once in each direction, nothing else."""
    with pytest.raises((ValueError, IndexError), match=match):
        Graph.from_edge_index(edge_index, n_nodes=3)


# ── Derived graphs, pickling, JSON ────────────────────────────────────────────


def test_edge_subgraph_keeps_nodes_and_drops_stale_metadata() -> None:
    """Every node stays; edge attributes follow the mask; measured metadata is dropped."""
    graph = Graph(
        EDGES,
        n_nodes=6,
        labels=[0, 0, 1, 1, 2, 2],
        metadata={"homophily": 0.5},
        edge_attrs={"w": [1.0, 2.0, 3.0, 4.0]},
    )
    keep = np.array([True, False, True, False])
    sub = graph.edge_subgraph(keep)
    assert sub.n_nodes == 6
    np.testing.assert_array_equal(sub.edges, EDGES[keep])
    np.testing.assert_array_equal(sub.labels, graph.labels)
    np.testing.assert_array_equal(sub.edge_attrs["w"], [1.0, 3.0])
    assert dict(sub.metadata) == {}
    with pytest.raises(ValueError, match="boolean"):
        graph.edge_subgraph(np.array([0, 2]))


def test_pickle_round_trip_keeps_everything_read_only() -> None:
    """A pickled Graph comes back equal, frozen, with its attributes."""
    graph = plekton.mixing_graph(60, mean_degree=4.0, strength={"mean": 0.5}, seed=1)
    back = pickle.loads(pickle.dumps(graph))  # noqa: S301 - our own bytes
    np.testing.assert_array_equal(back.edges, graph.edges)
    np.testing.assert_array_equal(back.edge_attrs["strength"], graph.edge_attrs["strength"])
    assert back.metadata["seed"] == graph.metadata["seed"]
    assert back.metadata["mixing"] == graph.metadata["mixing"]
    assert not back.edges.flags.writeable
    with pytest.raises(TypeError):
        back.metadata["clustering"]["target"] = 1.0


def test_from_json_round_trips_and_refuses_misnumbered_nodes() -> None:
    """to_json then from_json gives the same edges; node ids must be 0..n in order."""
    graph = plekton.generate_csbm(50, 2, 0.8, 4.0, 3, 1.0, seed=6)
    back = Graph.from_json(plekton.to_json(graph))
    np.testing.assert_array_equal(np.sort(back.edges, axis=0), np.sort(graph.edges, axis=0))
    assert back.n_nodes == graph.n_nodes
    document = {
        "metadata": {"schema": "plekton.graph/v1", "n_nodes": 2, "n_edges": 1, "homophily": None},
        "nodes": [{"id": 1, "community": 0}, {"id": 0, "community": 0}],
        "edges": [{"source": 0, "target": 1}],
    }
    with pytest.raises(ValueError, match="position 0 has id 1"):
        Graph.from_json(document)


# ── Undefined values: None with a reason, never a made-up number ─────────────


def _skipped(metadata: Mapping[str, Any], metric: str) -> list[Any]:
    """Return the ``metrics_skipped`` entries naming ``metric``."""
    return [entry for entry in metadata.get("metrics_skipped", ()) if entry["metric"] == metric]


@pytest.mark.parametrize(
    "generate",
    [
        lambda: plekton.generate_sbm(10, 2, 0.0, 0.0, seed=0),
        lambda: plekton.generate_sbm_from_fit(10, [5, 5], np.zeros((2, 2)), seed=0),
        lambda: plekton.generate_csbm(10, 2, 0.7, 0.0, 3, 1.0, seed=0),
    ],
)
def test_a_graph_drawn_without_edges_has_no_homophily(generate: Callable[[], Graph]) -> None:
    """No edge: ``homophily`` is ``None`` with the same reason the JSON writer records."""
    graph = generate()
    assert graph.n_edges == 0
    assert graph.metadata["homophily"] is None
    written = json.loads(plekton.to_json(graph))["metadata"]
    assert written["homophily"] is None
    assert _skipped(graph.metadata, "homophily") == _skipped(written, "homophily")
    assert _skipped(written, "homophily") == [
        {"metric": "homophily", "reason": "undefined here: the graph has no edges"},
    ]


def test_a_single_community_has_homophily_one_everywhere() -> None:
    """One block: the generator, its JSON and the metric API all say 1.0."""
    graph = plekton.generate_sbm(30, 1, 0.3, 0.0, seed=1)
    assert graph.n_edges > 0
    assert graph.metadata["homophily"] == 1.0
    assert "metrics_skipped" not in graph.metadata
    assert plekton.metrics.homophily(graph) == 1.0
    assert json.loads(plekton.to_json(graph))["metadata"]["homophily"] == 1.0


def test_to_json_without_labels_writes_no_homophily() -> None:
    """An unlabelled graph is written without community, and its homophily is null with why."""
    g = Graph(EDGES, n_nodes=4)
    v2 = json.loads(plekton.to_json(g))
    assert all("community" not in node for node in v2["nodes"])
    assert v2["metadata"]["homophily"] is None
    assert _skipped(v2["metadata"], "homophily") == [
        {"metric": "homophily", "reason": "undefined here: the graph carries no labels"},
    ]
    assert Graph.from_json(json.dumps(v2)).labels is None


def test_from_json_does_not_invent_missing_metrics() -> None:
    """A document without ``avg_degree_actual`` or ``n_components`` reads without them, not 0."""
    document = {
        "metadata": {"schema": "plekton.graph/v1", "n_nodes": 2, "n_edges": 1, "homophily": None},
        "nodes": [{"id": 0, "community": 0}, {"id": 1, "community": 0}],
        "edges": [{"source": 0, "target": 1}],
    }
    metadata = Graph.from_json(document).metadata
    assert "avg_degree_actual" not in metadata
    assert "n_components" not in metadata
    assert "density" not in metadata


def test_to_hetero_data_refuses_a_graph() -> None:
    """A homogeneous Graph has no types to map; the error names PyG's own conversion."""
    with pytest.raises(TypeError, match="to_heterogeneous"):
        to_hetero_data(Graph(EDGES, n_nodes=4))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_node_features_are_refused(bad: float) -> None:
    """NaN and Inf in ``x`` are rejected at Graph construction instead of propagating."""
    x = np.array([[bad, 1.0], [0.0, 1.0], [1.0, 0.0], [0.5, 0.5]], dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        Graph(EDGES, n_nodes=4, x=x)


# ── Seeds ─────────────────────────────────────────────────────────────────────


def test_the_recorded_seed_is_the_seed_that_ran() -> None:
    """An explicit seed is recorded as given; a drawn one regenerates the same graph."""
    assert plekton.generate_ba(50, seed=123).metadata["seed"] == 123
    drawn = plekton.generate_csbm(80, 2, 0.7, 4.0, 3, 1.0)
    replay = plekton.generate_csbm(80, 2, 0.7, 4.0, 3, 1.0, seed=drawn.metadata["seed"])
    np.testing.assert_array_equal(drawn.edges, replay.edges)
    np.testing.assert_array_equal(drawn.x, replay.x)


@pytest.mark.parametrize("seed", [True, -1, 2**64, 1.5])
def test_an_invalid_seed_is_refused(seed: object) -> None:
    """A seed is an integer in [0, 2**64); bools and floats are not coerced."""
    with pytest.raises((TypeError, ValueError)):
        plekton.generate_sbm(20, 2, 0.5, 0.1, seed=seed)


# ── Every graph-consuming function refuses the step-1c format errors ──────────

_SCORES3 = np.ones(3)
_CALLERS: dict[str, Callable[[Any], object]] = {
    "metrics.homophily": lambda e: plekton.metrics.homophily(e, n_nodes=4, labels=[0, 0, 1, 1]),
    "metrics.attribute_mixing": lambda e: plekton.metrics.attribute_mixing(
        e,
        n_nodes=4,
        labels=[0, 0, 1, 1],
    ),
    "metrics.clustering": lambda e: plekton.metrics.clustering(e, n_nodes=4),
    "metrics.transitivity": lambda e: plekton.metrics.transitivity(e, n_nodes=4),
    "metrics.assortativity": lambda e: plekton.metrics.assortativity(e, n_nodes=4),
    "metrics.components": lambda e: plekton.metrics.components(e, n_nodes=4),
    "metrics.density": lambda e: plekton.metrics.density(e, n_nodes=4),
    "metrics.degree_summary": lambda e: plekton.metrics.degree_summary(e, n_nodes=4),
    "metrics.degree_ks": lambda e: plekton.metrics.degree_ks(e, EDGES, n_nodes_a=4, n_nodes_b=4),
    "fit.fit_blockmodel": lambda e: plekton.fit.fit_blockmodel(e, n_nodes=4, labels="detect"),
    "fit.label_propagation": lambda e: plekton.fit.label_propagation(e, n_nodes=4),
    "fit.overlapping_communities": lambda e: plekton.fit.overlapping_communities(e, n_nodes=4),
    "sparsify.similarity_scores": lambda e: plekton.sparsify.similarity_scores(
        e,
        "jaccard",
        n_nodes=4,
    ),
    "sparsify.approx_effective_resistance": lambda e: plekton.sparsify.approx_effective_resistance(
        e,
        n_nodes=4,
    ),
    "sparsify.select_mask": lambda e: plekton.sparsify.select_mask(
        e,
        _SCORES3,
        "threshold",
        0.5,
        n_nodes=4,
    ),
    "sparsify.metric_backbone_mask": lambda e: plekton.sparsify.metric_backbone_mask(
        e,
        _SCORES3,
        n_nodes=4,
    ),
}
_FORMAT_ERRORS: dict[str, tuple[np.ndarray, type[Exception], str]] = {
    "a (2, E) array": (np.array([[0, 1, 2], [1, 2, 3]]), ValueError, "from_edge_index"),
    "an edge in both directions": (
        np.array([[0, 1], [1, 2], [1, 0]]),
        ValueError,
        "both directions",
    ),
    "an id outside [0, n_nodes)": (np.array([[0, 1], [2, 7], [1, 2]]), IndexError, "out of range"),
    "a non-integer dtype": (np.array([[0.0, 1.0], [1.0, 2.0], [0.0, 2.0]]), TypeError, "integer"),
}


@pytest.mark.parametrize("error", list(_FORMAT_ERRORS))
@pytest.mark.parametrize("caller", list(_CALLERS))
def test_every_function_refuses_a_malformed_edge_array(caller: str, error: str) -> None:
    """Each format error is refused with a clear message by every function, never absorbed."""
    edges, exc, match = _FORMAT_ERRORS[error]
    with pytest.raises(exc, match=match):
        _CALLERS[caller](edges)


def test_uint64_overflow_and_non_bool_directed_are_rejected() -> None:
    """uint64 values above int64::MAX and non-bool directed flags are rejected."""
    huge = np.array([[0, 2**63]], dtype=np.uint64)
    with pytest.raises(ValueError, match="int64"):
        Graph(huge, n_nodes=2)

    huge_labels = np.array([0, 2**63], dtype=np.uint64)
    with pytest.raises(ValueError, match="int64"):
        Graph(np.array([[0, 1]], dtype=np.int64), n_nodes=2, labels=huge_labels)

    ei = np.array([[0, 1], [1, 0]], dtype=np.int64)
    with pytest.raises(TypeError, match="bool"):
        Graph.from_edge_index(ei, n_nodes=2, directed="no")  # type: ignore[arg-type]


def test_from_json_validates_schema_feature_overflow_and_community_range(tmp_path: Path) -> None:
    """from_json rejects wrong schema, overflowing features, and i64-overflowing communities."""
    base = json.loads(plekton.to_json(Graph(np.array([[0, 1]], dtype=np.int64), n_nodes=2)))

    bad_schema = {**base, "metadata": {**base["metadata"], "schema": "plekton.other/v9"}}
    with pytest.raises(ValueError, match="schema"):
        Graph.from_json(json.dumps(bad_schema))

    big_feat = {
        **base,
        "nodes": [
            {"id": 0, "community": 0, "features": [1e39]},
            {"id": 1, "community": 0, "features": [1.0]},
        ],
    }
    # Beyond float32 but a double: v2 keeps it, v1 (written from float32) cannot hold it.
    v2_x = Graph.from_json(json.dumps(big_feat)).x
    assert v2_x is not None
    assert v2_x[0, 0] == 1e39
    v1_feat = {**big_feat, "metadata": {**base["metadata"], "schema": "plekton.graph/v1"}}
    with pytest.raises(ValueError, match="finite"):
        Graph.from_json(json.dumps(v1_feat))
    with pytest.raises(ValueError, match="out of range"):
        Graph.from_json(json.dumps(big_feat).replace("1e+39", "1e400"))

    bad_comm = {
        **base,
        "nodes": [
            {"id": 0, "community": 2**63},
            {"id": 1, "community": 0},
        ],
    }
    with pytest.raises((OverflowError, ValueError)):
        Graph.from_json(json.dumps(bad_comm))

    missing_dir_file = tmp_path / "does-not-exist" / "graph.json"
    with pytest.raises(OSError, match=r"I/O|No such file|not found|cannot find"):
        plekton.to_json(Graph(np.array([[0, 1]], dtype=np.int64), n_nodes=2), path=missing_dir_file)


def test_package_exposes_version() -> None:
    """Top-level plekton.__version__ matches the installed distribution metadata."""
    assert isinstance(plekton.__version__, str)
    assert plekton.__version__ == version("plekton")
    assert "__version__" in plekton.__all__


def test_graph_weights_validation_subgraph_pickle_and_edge_index() -> None:
    """Positive finite edge weights round-trip across Graph, edge_subgraph, pickle and PyG."""
    w = np.array([0.5, 1.5, 2.0, 3.25], dtype=np.float64)
    g = Graph(EDGES, n_nodes=4, weights=w)
    assert g.weights is not None
    assert not g.weights.flags.writeable
    np.testing.assert_array_equal(g.weights, w)
    assert "weighted" in repr(g)

    sub = g.edge_subgraph([True, False, True, False])
    assert sub.weights is not None
    np.testing.assert_array_equal(sub.weights, [0.5, 2.0])

    unpickled = pickle.loads(pickle.dumps(g))  # noqa: S301
    np.testing.assert_array_equal(unpickled.weights, w)

    w_doubled = np.concatenate((w, w))
    from_ei = Graph.from_edge_index(g.edge_index, n_nodes=4, weights=w_doubled)
    np.testing.assert_array_equal(from_ei.weights, w)

    for bad_w in ([0.0, 1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, 1.0], [float("nan"), 1.0, 1.0, 1.0]):
        with pytest.raises(ValueError, match=r"finite|positive"):
            Graph(EDGES, n_nodes=4, weights=bad_w)
    with pytest.raises(ValueError, match="asymmetric"):
        Graph.from_edge_index(g.edge_index, n_nodes=4, weights=np.arange(1, 9, dtype=np.float64))
    with pytest.raises(ValueError, match="shape"):
        Graph(np.empty((0, 2), dtype=np.int64), n_nodes=2, weights=np.empty((2, 0)))
    with pytest.raises(TypeError, match="numeric"):
        Graph(np.empty((0, 2), dtype=np.int64), n_nodes=2, weights=np.array([], dtype=bool))


def test_v2_json_preserves_unlabelled_weighted_directed_and_seed() -> None:
    """v2 JSON keeps labels=None, directed arcs, weights, and records seed & plekton_version."""
    edges = np.array([[0, 1], [1, 0], [2, 0]], dtype=np.int64)
    weights = np.array([0.25, 0.75, 2.5], dtype=np.float64)
    g = Graph(edges, n_nodes=3, weights=weights, directed=True)
    doc_str = plekton.to_json(g)
    doc = json.loads(doc_str)
    assert doc["metadata"]["schema"] == "plekton.graph/v2"
    assert doc["metadata"]["plekton_version"] == plekton.__version__
    assert doc["metadata"]["directed"] is True
    assert doc["metadata"]["weighted"] is True
    assert doc["metadata"]["homophily"] is None

    back = Graph.from_json(doc_str)
    assert back.labels is None
    assert back.directed is True
    assert back.weights is not None
    np.testing.assert_array_equal(back.edges, edges)
    np.testing.assert_array_equal(back.weights, weights)

    # Mismatched metadata.n_nodes on an unlabelled v2 JSON must be refused.
    bad_n = json.loads(plekton.to_json(Graph([[0, 1]], n_nodes=2)))
    bad_n["metadata"]["n_nodes"] = 5
    with pytest.raises(ValueError, match="n_nodes"):
        Graph.from_json(bad_n)

    # AMEL-18: generate_from_config without seed draws and records metadata["seed"].
    cfg = json.dumps(
        {
            "model_type": "sbm",
            "parameters": {"n_nodes": 20, "n_communities": 2, "homophily": 0.8, "avg_degree": 4.0},
        },
    )
    out = json.loads(plekton.generate_from_config(cfg))
    assert isinstance(out["metadata"]["seed"], int)


def test_v2_json_keeps_generator_metadata_in_sorted_order() -> None:
    """Generator metadata survives to_json / from_json, written after the computed keys."""
    g = plekton.generate_hyperbolic(200, 4.0, include_coords=True, seed=1)
    text = plekton.to_json(g)
    doc = json.loads(text)
    assert list(doc["metadata"])[-5:] == ["avg_degree", "gamma", "model", "mu", "temperature"]
    back = Graph.from_json(text)
    assert {key: back.metadata[key] for key in g.metadata} == dict(g.metadata)
    assert plekton.to_json(back) == text
    doc["metadata"]["model"] = "x"
    assert Graph.from_json(doc).metadata["model"] == "x"
    with pytest.raises(ValueError, match="feature_schema"):
        plekton.to_json(Graph(EDGES, n_nodes=4, metadata={"feature_schema": 5}))
    named = Graph(EDGES, n_nodes=4, metadata={"feature_schema": "xy"})
    assert json.loads(plekton.to_json(named))["metadata"]["feature_schema"] == "xy"


def test_v2_json_round_trips_features_and_weights_bit_for_bit() -> None:
    """Features are written as float64 and weights read back exactly, without 1-ulp drift."""
    x = np.array([[0.1], [1e-50], [16777217.0], [1e300]])
    weights = [903.8864378145753, 0.12083969545202869, 217.70637637688162]
    g = Graph([[0, 1], [1, 2], [2, 3]], n_nodes=4, x=x, weights=weights)
    back = Graph.from_json(plekton.to_json(g))
    assert back.x is not None
    assert back.x.dtype == np.float64
    np.testing.assert_array_equal(back.x, x)
    np.testing.assert_array_equal(back.weights, weights)
    v1 = {
        "metadata": {"schema": "plekton.graph/v1", "n_nodes": 2, "n_edges": 1, "homophily": 1.0},
        "nodes": [
            {"id": 0, "community": 0, "features": [0.1]},
            {"id": 1, "community": 0, "features": [2.5]},
        ],
        "edges": [{"source": 0, "target": 1}],
    }
    v1_x = Graph.from_json(v1).x
    assert v1_x is not None
    assert v1_x.dtype == np.float32
    np.testing.assert_array_equal(v1_x, np.array([[0.1], [2.5]], dtype=np.float32))


def test_npz_roundtrip_is_deterministic_and_signed(tmp_path: Path) -> None:
    """Graph.save_npz / Graph.from_npz are byte-identical and carry the schema and version."""
    g = Graph(
        EDGES,
        n_nodes=4,
        labels=[0, 0, 1, 1],
        x=np.arange(8, dtype=np.float32).reshape(4, 2),
        weights=[1.0, 2.0, 3.0, 4.0],
        edge_attrs={"tag": np.array([10, 20, 30, 40], dtype=np.int32)},
        metadata={"seed": 42},
    )
    p1 = tmp_path / "g1.npz"
    p2 = tmp_path / "g2.npz"
    g.save_npz(p1)
    g.save_npz(p2)
    assert p1.read_bytes() == p2.read_bytes()

    with np.load(p1, allow_pickle=False) as zf:
        assert str(zf["plekton_schema"].item()) == "plekton.graph/v2"
        assert str(zf["plekton_version"].item()) == plekton.__version__

    back = Graph.from_npz(p1)
    np.testing.assert_array_equal(back.edges, g.edges)
    np.testing.assert_array_equal(back.labels, g.labels)
    np.testing.assert_array_equal(back.x, g.x)
    np.testing.assert_array_equal(back.weights, g.weights)
    np.testing.assert_array_equal(back.edge_attrs["tag"], g.edge_attrs["tag"])
    # plekton_version is provenance in the header, never copied into metadata,
    # so a load-save cycle rewrites the same bytes.
    assert dict(back.metadata) == {"seed": 42}
    p3 = tmp_path / "g3.npz"
    back.save_npz(p3)
    assert p3.read_bytes() == p1.read_bytes()


def test_failed_save_npz_leaves_the_existing_file_intact(tmp_path: Path) -> None:
    """A save that fails midway keeps the old file and leaves no partial archive."""
    target = tmp_path / "x.npz"
    Graph(EDGES, n_nodes=4).save_npz(target)
    before = target.read_bytes()
    bad = Graph([[0, 1]], n_nodes=2, edge_attrs={"o": np.array([object()], dtype=object)})
    with pytest.raises(ValueError, match="allow_pickle"):
        bad.save_npz(target)
    assert target.read_bytes() == before
    with pytest.raises(ValueError, match="allow_pickle"):
        bad.save_npz(tmp_path / "new.npz")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["x.npz"]
