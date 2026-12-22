# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ilias Laoukili
"""Regression tests pinning every concrete bug uncovered during the repository audit."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import networkx as nx
import numpy as np
import plekton
import pytest
from plekton import _plekton as ext
from plekton import null, temporal
from plekton.nx import networkx_to_json, to_networkx

ROOT = Path(__file__).resolve().parents[2]


def test_fit_hawkes_undirected_rejects_mismatched_source_target_lengths() -> None:
    """FFI must never silently truncate mismatched sources/targets via .zip()."""
    with pytest.raises(ValueError, match="sources length"):
        ext.temporal.fit_hawkes_params_undirected(
            2,
            np.array([0, 1, 0, 1], dtype=np.int64),
            np.array([1, 0, 1, 0, 999999], dtype=np.int64),
            np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
            3.0,
        )


def test_temporal_uint64_wraparound_precision_and_immutability() -> None:
    """EventGraph rejects uint64>INT64_MAX, float64 precision-loss steps, and mutation."""
    with pytest.raises(ValueError, match="int64 max"):
        temporal.EventGraph(
            [[0, 1]],
            [0.0],
            n_nodes=2,
            event_ids=np.array([2**63], dtype=np.uint64),
        )

    eg_big_t = temporal.EventGraph([[0, 1], [0, 1]], [1e17, 1e17 + 16.0], n_nodes=2)
    with pytest.raises(ValueError, match="float64 precision"):
        eg_big_t.to_snapshot_graph(window_size=1.0, step=1.0)

    eg = temporal.EventGraph([[0, 1]], [0.0], n_nodes=2)
    with pytest.raises(AttributeError, match="immutable"):
        eg._n_nodes = 999  # type: ignore[misc]  # noqa: SLF001

    sg = temporal.generate_temporal_snapshots(6, 2, 3, p_in=0.5, p_out=0.1, seed=1)
    with pytest.raises(AttributeError, match="immutable"):
        sg._n_nodes = 999  # type: ignore[misc]  # noqa: SLF001

    sig = temporal.generate_coupled_signals(plekton.generate_sbm(6, 2, 0.5, 0.1, seed=1), 4, seed=2)
    with pytest.raises(AttributeError, match="immutable"):
        sig._graph = plekton.Graph([], n_nodes=1)  # type: ignore[misc]  # noqa: SLF001


def test_graph_rejects_bad_empty_arrays_and_unsafe_attr_names_and_corrupt_npz(
    tmp_path: Path,
) -> None:
    """Empty arrays still check shape/dtype; attr names reject traversal; .npz checks dtypes."""
    with pytest.raises(TypeError, match="integer"):
        plekton.Graph(np.empty((0, 5), dtype=str), n_nodes=3)
    with pytest.raises(ValueError, match="shape"):
        plekton.Graph(np.empty((0, 5), dtype=np.int64), n_nodes=3)
    with pytest.raises(TypeError, match="integer"):
        plekton.Graph.from_edge_index(np.empty((5, 0), dtype=str), n_nodes=3)
    with pytest.raises(TypeError, match="integer"):
        plekton.Graph([], n_nodes=0, labels=np.empty((0, 5), dtype=str))

    with pytest.raises(ValueError, match="invalid edge_attrs name"):
        plekton.Graph([[0, 1]], n_nodes=2, edge_attrs={"../escape": [1.0]})

    # Corrupted .npz with float edges or string directed flag must fail cleanly.
    bad_npz = tmp_path / "corrupt.npz"
    np.savez(
        bad_npz,
        plekton_schema=np.asarray("plekton.graph/v2", dtype=str),
        plekton_version=np.asarray("0.2.0", dtype=str),
        n_nodes=np.asarray(2, dtype=np.int64),
        directed=np.asarray("false", dtype=str),
        edges=np.asarray([[0.9, 1.9]], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="0-D bool scalar"):
        plekton.Graph.from_npz(bad_npz)


def test_json_to_graph_and_networkx_strict_validation() -> None:
    """_plekton.json_to_graph validates edge bounds/simplicity; nx converters enforce parity."""
    bad_doc = {
        "metadata": {"schema": "plekton.graph/v2", "n_nodes": 2, "n_edges": 1},
        "nodes": [{"id": 0}, {"id": 1}],
        "edges": [{"source": 0, "target": 999}],
    }
    with pytest.raises(ValueError, match=r"outside 0\.\.2"):
        ext.json_to_graph(json.dumps(bad_doc))

    with pytest.raises(ValueError, match=r"outside 0\.\.2"):
        to_networkx(bad_doc)

    unknown_schema = {
        "metadata": {"schema": "plekton.graph/v99", "n_nodes": 2, "n_edges": 1},
        "nodes": [{"id": 0, "community": 0}, {"id": 1, "community": 1}],
        "edges": [{"source": 0, "target": 1}],
    }
    with pytest.raises(ValueError, match="schema"):
        to_networkx(unknown_schema)

    g_partial = nx.Graph()
    g_partial.add_node(0, features=[1.0, 2.0])
    g_partial.add_node(1)
    with pytest.raises(ValueError, match="all nodes or none"):
        networkx_to_json(g_partial)


def test_diffusion_rejects_unlabelled_single_node_and_malformed_checkpoint(
    tmp_path: Path,
) -> None:
    """Unlabelled 1-node graphs fail cleanly before backward; malformed checkpoints fail load."""
    torch = pytest.importorskip("torch")
    from plekton.diffusion import DIFFUSION_SCHEMA, DiscreteGraphDiffusion  # noqa: PLC0415

    model = DiscreteGraphDiffusion(n_steps=2, hidden_dim=8, n_layers=1, n_heads=2, seed=0)
    with pytest.raises(ValueError, match=r"outside \[2,"):
        model.fit([plekton.Graph([], n_nodes=1)], epochs=1, device="cpu")

    bad_ckpt = tmp_path / "bad.pt"
    torch.save({"plekton_schema": DIFFUSION_SCHEMA, "config": {}}, bad_ckpt)
    with pytest.raises(ValueError, match="malformed diffusion checkpoint"):
        DiscreteGraphDiffusion.load(bad_ckpt)


def test_null_distribution_chunked_custom_matches_rust_beyond_batch_boundary() -> None:
    """Chunked custom-callable null distribution stays identical to Rust across >32 samples."""
    g = plekton.generate_sbm(40, 2, 0.35, 0.05, seed=5)
    r_rust = null.null_distribution(g, "transitivity", n_samples=70, seed=123)
    r_py = null.null_distribution(g, plekton.metrics.transitivity, n_samples=70, seed=123)
    np.testing.assert_allclose(r_rust["samples"], r_py["samples"], rtol=1e-12, atol=1e-12)


def test_verify_verus_sync_rejects_assume_specification_and_unknown_chars() -> None:
    """Strict Verus sync script catches assume_specification and unrecognized characters."""
    script = ROOT / "scripts" / "verify_verus_sync.py"
    spec = importlib.util.spec_from_file_location("verify_verus_sync_under_test", script)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "assume_specification" in mod.FORBIDDEN_TCB_TOKENS
    with pytest.raises(ValueError, match="unrecognized token"):
        mod.tokenize("fn f() { $ }")
