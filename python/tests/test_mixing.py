# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Graphs with a mixing target per node attribute, through the native Python bindings."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

plekton = pytest.importorskip("plekton")


def test_marriage_layer_is_heterophilous_on_sex() -> None:
    """A matching inside households, every tie between a woman and a man."""
    n = 60
    graph = plekton.mixing_graph(
        n,
        attributes={"sex": ["female" if i % 2 == 0 else "male" for i in range(n)]},
        groups=[f"h{i // 6}" for i in range(n)],
        degrees=[1] * n,
        max_degree=1,
        mixing={"sex": {"within": 0.0}},
        seed=1,
    )
    assert isinstance(graph, plekton.Graph)
    assert graph.edges.shape == (n // 2, 2)
    assert graph.edges.dtype == np.int64
    assert all(int(a) % 2 != int(b) % 2 and int(a) // 6 == int(b) // 6 for a, b in graph.edges)
    assert graph.metadata["mixing"]["sex"]["r"] == pytest.approx(-1.0)


def test_friend_layer_is_homophilous_on_milieu() -> None:
    """Two targets met at once: homophilous on milieu, random on age."""
    n = 600
    graph = plekton.mixing_graph(
        n,
        attributes={
            "milieu": [("a", "b", "c")[i % 3] for i in range(n)],
            "age": [("young", "old")[(i // 3) % 2] for i in range(n)],
        },
        mean_degree=5,
        degree_spread=0.5,
        mixing={"milieu": {"within": 0.7}, "age": {"within": 0.5}},
        seed=2,
    )
    for report in graph.metadata["mixing"].values():
        assert report["within"] == pytest.approx(report["target"], abs=0.03)
    milieu = graph.metadata["mixing"]["milieu"]
    assert milieu["within"] > milieu["random"]


def test_bad_request_raises() -> None:
    """A target on an attribute that is not given is refused."""
    with pytest.raises(ValueError, match="not among the attributes"):
        plekton.mixing_graph(3, mean_degree=1, mixing={"sex": {"within": 0.5}})


def test_unknown_matrix_category_raises() -> None:
    """``B`` for ``b`` is refused; it used to drop half the edges and report the target as met."""
    spec: dict[str, Any] = {
        "nodes": 2000,
        "attributes": {"c": ["a", "b"] * 1000},
        "mean_degree": 6.0,
        "mixing": {"c": {"matrix": {"a": {"a": 0.5}, "B": {"B": 0.5}}}},
        "seed": 1,
    }
    with pytest.raises(ValueError, match="category 'B', which no node has"):
        plekton.mixing_graph(**spec)
    with pytest.raises(ValueError, match="category 'B', which no node has"):
        plekton.generate_mixing_graph_json(json.dumps(spec))
    spec["mixing"]["c"]["matrix"] = {"a": {"a": 0.5}, "b": {"b": 0.5}}
    assert plekton.mixing_graph(**spec).n_edges == 6000


def test_wanted_degrees_are_met() -> None:
    """300 graphs of 200 nodes with degrees 1 to 7: more than half of them missed some."""
    rng = np.random.default_rng(0)
    for seed in range(300):
        degrees = rng.integers(1, 8, 200)
        while degrees.sum() % 2:
            degrees = rng.integers(1, 8, 200)
        graph = plekton.mixing_graph(200, degrees=degrees.tolist(), seed=seed)
        np.testing.assert_array_equal(np.bincount(graph.edges.ravel(), minlength=200), degrees)
        assert graph.metadata["unmet_degrees"] == 0


def test_unmet_degrees_are_counted() -> None:
    """Three ties for each of five nodes is an odd sum: one node stays short."""
    graph = plekton.mixing_graph(5, degrees=[3] * 5, seed=1)
    assert graph.n_edges == 7
    assert graph.metadata["unmet_degrees"] == 1


@pytest.mark.parametrize(
    ("mean", "options"),
    [
        (0.3, {}),
        (1.5, {}),
        (2.4, {}),
        (2.5, {}),
        (10.0, {"degree_spread": 1.5, "max_degree": 20}),
    ],
)
def test_mean_degree_is_the_one_asked_for(mean: float, options: dict[str, Any]) -> None:
    """These gave 1, 2, 2, 3 and 6.2, and ``wanted_degree`` showed the same rounded values."""
    graph = plekton.mixing_graph(2000, mean_degree=mean, seed=1, **options)
    assert graph.metadata["wanted_degree"] == mean
    assert graph.metadata["mean_degree"] == pytest.approx(mean)
    assert 2 * graph.n_edges / 2000 == pytest.approx(mean)


def test_mean_degree_above_the_limits_raises() -> None:
    """Five nodes have four others each; a mean of 10 used to become 4 in silence."""
    with pytest.raises(ValueError, match="mean_degree 10 is above 4"):
        plekton.mixing_graph(5, mean_degree=10.0)


@pytest.mark.parametrize(
    ("category", "target", "degree"),
    [
        (lambda i: f"c{i // 10}", {"within": 0.5}, 4),
        (
            lambda i: "few" if i < 5 else "many",
            {"matrix": {"many": {"few": 0.9, "many": 0.1}, "few": {"many": 0.1}}},
            8,
        ),
    ],
    ids=["many small categories", "five popular nodes"],
)
def test_directed_time_does_not_follow_the_square_of_the_nodes(
    category: Callable[[int], str],
    target: dict[str, Any],
    degree: int,
) -> None:
    """These graphs took 6 s or more, four times as long for twice the nodes; now about 0.2 s."""
    n = 40_000
    categories = [category(i) for i in range(n)]
    start = time.perf_counter()
    graph = plekton.mixing_graph(
        n,
        attributes={"c": categories},
        mean_degree=degree,
        directed=True,
        mixing={"c": target},
        seed=1,
    )
    assert time.perf_counter() - start < 3.0
    assert np.all(np.bincount(graph.edges[:, 0], minlength=n) == degree)


def test_overlapping_communities_share_a_bridge() -> None:
    """A person with friends in two circles belongs to both."""
    circle_a = [(a, b) for a in range(8) for b in range(a + 1, 8)]
    circle_b = [(a, b) for a in range(8, 16) for b in range(a + 1, 16)]
    bridge = [(v, 16) for v in (0, 1, 2, 3, 8, 9, 10, 11)]
    graph = plekton.Graph(circle_a + circle_b + bridge, n_nodes=17)
    found = plekton.fit.overlapping_communities(graph, seed=1)
    assert sum(16 in c for c in found) == 2
    assert len(found) == 2


def test_clustering_target_closes_triangles() -> None:
    """Rewiring closes triangles toward the requested transitivity while keeping mixing."""
    n = 300
    milieu = [["a", "b", "c"][i % 3] for i in range(n)]
    plain = plekton.mixing_graph(
        n,
        attributes={"milieu": milieu},
        mean_degree=6.0,
        mixing={"milieu": {"within": 0.6}},
        seed=2,
    )
    clustered = plekton.mixing_graph(
        n,
        attributes={"milieu": milieu},
        mean_degree=6.0,
        mixing={"milieu": {"within": 0.6}},
        clustering=0.25,
        seed=2,
    )
    assert plain.metadata["clustering"]["transitivity"] < 0.1
    assert clustered.metadata["clustering"]["transitivity"] == pytest.approx(0.25, abs=0.03)
    assert clustered.metadata["mixing"]["milieu"]["within"] == pytest.approx(0.6, abs=0.04)


def test_directed_layer_has_popular_nodes() -> None:
    """Directed layer with popularity_spread produces heavy-tailed in-degrees."""
    n = 800
    graph = plekton.mixing_graph(n, mean_degree=5.0, directed=True, popularity_spread=1.5, seed=3)
    followers = np.bincount(graph.edges[:, 1], minlength=n)
    assert graph.directed
    assert graph.n_edges == 5 * n
    assert int(followers.max()) > 8 * 5


def test_strengths_come_with_the_ties() -> None:
    """Strengths are a read-only float64 edge attribute aligned with the edges."""
    graph = plekton.mixing_graph(
        100,
        mean_degree=4.0,
        strength={"mean": 0.5, "spread": 0.3},
        seed=1,
    )
    strengths = graph.edge_attrs["strength"]
    assert isinstance(strengths, np.ndarray)
    assert strengths.dtype == np.float64
    assert len(strengths) == graph.n_edges
    assert np.all((strengths > 0) & (strengths < 1))
    assert not strengths.flags.writeable


@pytest.mark.parametrize("kind", ["undirected", "directed"])
def test_mixing_output_is_a_simple_graph(kind: str) -> None:
    """mixing_graph output passes the full Graph validation: no loop, no repeat."""
    directed = kind == "directed"
    n = 300
    graph = plekton.mixing_graph(
        n,
        attributes={"milieu": [("a", "b", "c")[i % 3] for i in range(n)]},
        mean_degree=8.0,
        degree_spread=0.8,
        clustering=None if directed else 0.3,
        directed=directed,
        mixing={"milieu": {"within": 0.7}},
        seed=11,
    )
    # The generator wraps its output without the O(E log E) checks; re-check it in full.
    plekton.Graph(np.array(graph.edges), n_nodes=n, directed=directed)


def test_a_drawn_seed_is_recorded_and_reproduces_the_graph() -> None:
    """seed=None draws a seed, records it, and that seed regenerates the same graph."""
    first = plekton.mixing_graph(200, mean_degree=4.0)
    seed = first.metadata["seed"]
    again = plekton.mixing_graph(200, mean_degree=4.0, seed=seed)
    np.testing.assert_array_equal(first.edges, again.edges)


@pytest.mark.parametrize(
    "build",
    [
        lambda: plekton.mixing_graph(0, mean_degree=3.0, seed=1),
        lambda: plekton.mixing_graph(5, degrees=[0] * 5, seed=1),
    ],
)
def test_no_node_to_average_over_gives_no_mean_degree(build: Callable[[], Any]) -> None:
    """No node can take a tie: the mean degrees are over nothing, so ``None`` with a reason."""
    graph = build()
    assert graph.n_edges == 0
    assert graph.metadata["wanted_degree"] is None
    assert graph.metadata["mean_degree"] is None
    reasons = graph.metadata["metrics_skipped"]
    assert [entry["metric"] for entry in reasons] == ["wanted_degree", "mean_degree"]
    assert all(entry["reason"].startswith("undefined here: ") for entry in reasons)


def test_transitivity_skipped_on_large_graphs_says_why() -> None:
    """Above 20 000 nodes the transitivity is not measured: ``None`` with a reason."""
    graph = plekton.mixing_graph(20_001, mean_degree=2.0, seed=1)
    assert graph.metadata["clustering"]["transitivity"] is None
    (entry,) = graph.metadata["metrics_skipped"]
    assert entry["metric"] == "transitivity"
    assert "20000" in entry["reason"]
    # A directed graph never has one, whatever its size: nothing was skipped.
    directed = plekton.mixing_graph(20_001, mean_degree=2.0, directed=True, seed=1)
    assert "metrics_skipped" not in directed.metadata


def test_generate_mixing_graph_json_and_matrix_target() -> None:
    """JSON wrapper and explicit matrix + strength['same'] targets round-trip cleanly."""
    n = 40
    spec = {
        "nodes": n,
        "attributes": {"group": ["a" if i < n // 2 else "b" for i in range(n)]},
        "degrees": [4] * n,
        "mixing": {
            "group": {
                "matrix": {
                    "a": {"a": 0.4, "b": 0.1},
                    "b": {"a": 0.1, "b": 0.4},
                },
            },
        },
        "strength": {"mean": 0.5, "spread": 0.1, "same": {"group": 1.0}},
        "seed": 3,
    }
    doc = json.loads(plekton.generate_mixing_graph_json(json.dumps(spec)))
    assert not doc["directed"]
    assert "group" in doc["mixing"]
    assert len(doc["edges"]) > 0
