# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""The heterogeneous bridge: what it builds, and what it refuses to invent."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from plekton.hetero import SCHEMA, FeaturesNotProvidedError, to_hetero_data

_N_USERS = 2


def artifact() -> dict[str, object]:
    """Build a miniature ``plekton.hetero-graph/v1`` document."""
    return {
        "schema": SCHEMA,
        "nodes": {
            "user": ["shop:user:alice", "shop:user:bob"],
            "item": ["shop:item:book1"],
        },
        "edges": [
            {
                "src_type": "user",
                "relation": "bought",
                "dst_type": "item",
                "edge_index": [[0, 1], [0, 0]],
            },
        ],
        "features": {"stance": "none", "why": "an entity graph's attributes are a string map"},
    }


def test_canonical_triples_survive_the_crossing() -> None:
    """Canonical triples survive the crossing."""
    data = to_hetero_data(artifact())
    assert set(data.node_types) == {"user", "item"}
    assert ("user", "bought", "item") in data.edge_types
    assert data["user"].num_nodes == _N_USERS
    assert data[("user", "bought", "item")].edge_index.shape == (2, 2)


def test_no_features_are_invented() -> None:
    """A structure-only graph must not acquire an ``x`` on the way through."""
    data = to_hetero_data(artifact())
    for node_type in data.node_types:
        assert "x" not in data[node_type], f"{node_type} acquired features"


def test_a_caller_who_needs_features_is_refused_rather_than_given_zeros() -> None:
    """A caller who needs features is refused rather than given zeros."""
    with pytest.raises(FeaturesNotProvidedError) as raised:
        to_hetero_data(artifact(), require_features=True)
    assert "carries no node features" in str(raised.value)


def test_another_schema_is_refused_by_name() -> None:
    """Another schema is refused by name."""
    document = artifact() | {"schema": "plekton.graph/v1"}
    with pytest.raises(ValueError, match=SCHEMA) as raised:
        to_hetero_data(document)
    assert SCHEMA in str(raised.value)


def test_the_ids_travel_so_a_prediction_can_be_named() -> None:
    """Original entity ids are preserved on each node type."""
    data = to_hetero_data(artifact())
    assert data["user"].ids[1] == "shop:user:bob"


def test_duplicate_edge_triple_and_malformed_edge_index_are_refused() -> None:
    """Duplicate edge triples and non-(2, E) edge_index payloads fail loudly."""
    base = artifact()
    edge = {
        "src_type": "user",
        "relation": "bought",
        "dst_type": "item",
        "edge_index": [[0], [0]],
    }
    dup = {**base, "edges": [edge, edge]}
    with pytest.raises(ValueError, match="duplicate"):
        to_hetero_data(dup)

    bad_shape = {**base, "edges": [{**edge, "edge_index": [[0, 1]]}]}
    with pytest.raises(ValueError, match=r"\(2, E\)"):
        to_hetero_data(bad_shape)


def test_missing_nodes_or_edges_keys_are_refused() -> None:
    """A hetero document omitting ``nodes`` or ``edges`` fails loudly instead of returning empty."""
    with pytest.raises(ValueError, match="nodes"):
        to_hetero_data({"schema": SCHEMA, "edges": []})
    with pytest.raises(ValueError, match="edges"):
        to_hetero_data({"schema": SCHEMA, "nodes": {}})


@pytest.mark.parametrize(
    ("edge", "message"),
    [
        ({"edge_index": [[5, 1], [0, 0]]}, "'user' has 2 nodes"),
        ({"edge_index": [[0, 1], [0, 9]]}, "'item' has 1 nodes"),
        ({"edge_index": [[0, -1], [0, 0]]}, "indices -1 to 0"),
        ({"src_type": "zz"}, "node type 'zz'"),
        ({"edge_index": [[0, 1], [0]]}, "rows differ in length"),
        ({"edge_index": [[0.5], [0]]}, "must hold integers"),
    ],
)
def test_edge_indices_are_checked_against_their_node_types(
    edge: dict[str, object],
    message: str,
) -> None:
    """B18: out-of-range, negative and undeclared-type indices reached PyG unchecked."""
    document = artifact()
    edges = document["edges"]
    assert isinstance(edges, list)
    edges[0].update(edge)
    with pytest.raises(ValueError, match=message):
        to_hetero_data(document)


def test_an_edge_block_without_a_key_is_refused_by_name() -> None:
    """A missing key raised a bare KeyError."""
    document = artifact()
    edges = document["edges"]
    assert isinstance(edges, list)
    del edges[0]["dst_type"]
    with pytest.raises(ValueError, match="missing dst_type"):
        to_hetero_data(document)


def test_require_features_with_a_provided_stance_says_why() -> None:
    """B18: stance 'provided' was refused as if the artifact said it had no features."""
    document = artifact()
    document["features"] = {"stance": "provided"}
    with pytest.raises(FeaturesNotProvidedError, match="has no field that carries them"):
        to_hetero_data(document, require_features=True)
