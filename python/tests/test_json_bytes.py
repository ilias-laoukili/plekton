# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""The JSON of ordinary graphs, frozen byte for byte.

Each SHA-256 below was originally computed on ``main`` (bc3b398) before metrics
that are undefined became ``None``, and re-frozen after ``degree_assortativity``
switched from the one-pass ``m * sum_jk - sum_half^2`` formula to the two-pass
mean-centered Newman formula (to avoid catastrophic cancellation on large
near-regular graphs), which shifts ``metadata.assortativity`` by at most ~1e-16
while leaving every other field and byte identical. A digest that moves means
the JSON contract moved; re-freeze it only deliberately, saying why.
"""

from __future__ import annotations

import hashlib
import json

import pytest

plekton = pytest.importorskip("plekton")


def _sbm(seed: int, **extra: object) -> dict[str, object]:
    """Return an SBM config (DC-SBM with ``theta_exponent``) of 60 nodes in 3 blocks."""
    parameters: dict[str, object] = {
        "n_nodes": 60,
        "n_communities": 3,
        "homophily": 0.8,
        "avg_degree": 6.0,
    }
    parameters.update(extra)
    return {"model_type": "sbm", "seed": seed, "parameters": parameters}


def _ba(seed: int) -> dict[str, object]:
    """Return a Barabási–Albert config of 60 nodes, 2 edges per new node, 3 label blocks."""
    return {
        "model_type": "ba",
        "seed": seed,
        "parameters": {"n_nodes": 60, "n_communities": 3, "m": 2},
    }


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_FROM_CONFIG = {
    "sbm-seed3": (
        _sbm(3),
        "59a8a33d2f6bd139030326139a16f05c12bbffa4a3d9c0a75daf5569173240b4",
    ),
    "sbm-seed11": (
        _sbm(11),
        "4a203810b7a26ff67b9608ee1ca6e700ea027871473598eeda51f1c2f6f2a73f",
    ),
    "dcsbm-seed3": (
        _sbm(3, theta_exponent=2.5),
        "4a88344b33c558e44762c1d500f9496ef65fd2311a78337cf39a41b0ab4a81ed",
    ),
    "dcsbm-seed11": (
        _sbm(11, theta_exponent=2.5),
        "ad178aab0f9877851784067fe1927c1cd30d4e3ae10ec6c6b5b507229bedfa9b",
    ),
    "ba-seed3": (
        _ba(3),
        "882717a360c65d32144c1dd86e6e4241c5a9cf07243af9915f6b266fa9f8f521",
    ),
    "ba-seed11": (
        _ba(11),
        "236527a66ced750b8cd40e101d5130e8fd115c254e9cc003de2e7da3d5387352",
    ),
}

_TO_JSON = {
    3: "002871478d865358d0c8342fe534d75dcbebc43f81559c1addf6995cff1891f7",
    11: "eb778cf3a2ac69e9efc350982a9d5e700f8bb6f505e37da0619486e34aeaff0e",
}


@pytest.mark.parametrize("name", sorted(_FROM_CONFIG))
def test_generate_from_config_v1_writes_the_same_bytes(name: str) -> None:
    """``generate_from_config`` with ``schema='v1'`` writes the exact frozen v1 bytes."""
    config, digest = _FROM_CONFIG[name]
    v1_cfg = {**config, "schema": "v1"}
    assert _sha256(plekton.generate_from_config(json.dumps(v1_cfg))) == digest


@pytest.mark.parametrize("seed", sorted(_TO_JSON))
def test_to_json_v1_writes_the_same_bytes(seed: int) -> None:
    """``to_json(..., schema='v1')`` writes the exact frozen v1 bytes."""
    graph = plekton.generate_sbm(60, 3, p_in=0.2, p_out=0.02, seed=seed)
    assert _sha256(plekton.to_json(graph, schema="v1")) == _TO_JSON[seed]


def test_v2_json_is_deterministic_and_stamps_producer_version() -> None:
    """Default ``v2`` exports are byte-identical across calls and stamp ``plekton_version``."""
    graph = plekton.generate_sbm(60, 3, p_in=0.2, p_out=0.02, seed=3)
    first = plekton.to_json(graph)
    second = plekton.to_json(graph)
    assert first == second
    meta = json.loads(first)["metadata"]
    assert meta["schema"] == "plekton.graph/v2"
    assert meta["plekton_version"] == plekton.__version__
    assert meta["seed"] == 3
