# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""The JSON of ordinary graphs, frozen byte for byte.

Each SHA-256 below was originally computed on ``main`` (bc3b398) before metrics
that are undefined became ``None``, and re-frozen after ``degree_assortativity``
switched from the one-pass ``m * sum_jk - sum_half^2`` formula to the two-pass
mean-centered Newman formula (to avoid catastrophic cancellation on large
near-regular graphs), which shifts ``metadata.assortativity`` by at most ~1e-16
while leaving every other field and byte identical. They were re-frozen on
``plekton.graph/v2`` when plekton stopped writing ``v1``; ``plekton_version`` is
masked before hashing, so a version bump alone moves no digest. A digest that
moves means the JSON contract moved; re-freeze it only deliberately, saying why.
"""

from __future__ import annotations

import hashlib
import json
import re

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
    masked = re.sub(r'"plekton_version": "[^"]*"', '"plekton_version": ""', text, count=1)
    return hashlib.sha256(masked.encode("utf-8")).hexdigest()


_FROM_CONFIG = {
    "sbm-seed3": (
        _sbm(3),
        "c4eff88fbd22b7259f7d7f9a0b4f0f33e2d7ffb6de28a4d2dd93908c4903d4ad",
    ),
    "sbm-seed11": (
        _sbm(11),
        "24b3f3f70b01102c2b2d964e2a949fb407d36da764e4e716fe7f6ceb698d211c",
    ),
    "dcsbm-seed3": (
        _sbm(3, theta_exponent=2.5),
        "6688cc5177fd946a9a9db14d6c101e68393e3148e683a531ddb9cc35d133a2ec",
    ),
    "dcsbm-seed11": (
        _sbm(11, theta_exponent=2.5),
        "325298f9a0a4f6e4cf3a93ea5e52f76e460a4ae707c3e076874423110b729a91",
    ),
    "ba-seed3": (
        _ba(3),
        "f4f004b34c9f1912c30711a1f6d182cf6c8f2b2be6eebf11f1268468274f0f66",
    ),
    "ba-seed11": (
        _ba(11),
        "a04020f906ad42f524fa8469bd6d9a2799e72e1ecf699ba03a22f090eb218ecf",
    ),
}

_TO_JSON = {
    3: "3f56e2bfd53e0c7f00fe01d880b2d31d8fcbc243e879b2a812ac786654a73832",
    11: "8db3a151a1d3b415a2ae842112239cbe0ec7002614f9e93b145b1a9bec60769f",
}


@pytest.mark.parametrize("name", sorted(_FROM_CONFIG))
def test_generate_from_config_writes_the_same_bytes(name: str) -> None:
    """``generate_from_config`` writes the exact frozen bytes."""
    config, digest = _FROM_CONFIG[name]
    assert _sha256(plekton.generate_from_config(json.dumps(config))) == digest


@pytest.mark.parametrize("seed", sorted(_TO_JSON))
def test_to_json_writes_the_same_bytes(seed: int) -> None:
    """``to_json`` writes the exact frozen bytes."""
    graph = plekton.generate_sbm(60, 3, p_in=0.2, p_out=0.02, seed=seed)
    assert _sha256(plekton.to_json(graph)) == _TO_JSON[seed]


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
